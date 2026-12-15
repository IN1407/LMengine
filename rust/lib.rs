//! Deterministic policy and filesystem operations shared with the Python gateway.
#![forbid(unsafe_code)]
pub mod launch;
pub mod metadata;
#[cfg(feature = "python")]
mod request;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{fs, io, path::Path};

/// Convert rows of LittleBit negative sign bits to the GGML Q1_0 wire format.
/// A block stores f16(1.0) and 128 positive sign bits. Padding multiplies zeros.
pub fn q1_blocks(data: &[u8], rows: usize) -> Result<Vec<u8>, &'static str> {
    if rows == 0 || data.is_empty() || data.len() % rows != 0 || (data.len() / rows) % 4 != 0 {
        return Err("Expected nonempty rows of little-endian 32-bit words");
    }
    let width = data.len() / rows;
    let stride = width.div_ceil(16) * 18;
    let mut out = vec![0xff; stride.checked_mul(rows).ok_or("Q1 buffer overflow")?];
    for (input, output) in data.chunks_exact(width).zip(out.chunks_exact_mut(stride)) {
        for (src, dst) in input.chunks(16).zip(output.chunks_exact_mut(18)) {
            dst[..2].copy_from_slice(&[0, 0x3c]);
            for (value, word) in dst[2..].iter_mut().zip(src) {
                *value = !*word;
            }
        }
    }
    Ok(out)
}

type Files = (Vec<String>, Vec<String>, Vec<String>);
type Ticket = (String, i32, u64);
type Slot = (String, u64);

/// One walk for all file types. Avoid probing hidden download trees and following directory links.
pub fn scan(root: &Path, link_files: bool) -> io::Result<Files> {
    let mut work = vec![root.to_path_buf()];
    let mut found = Files::default();
    while let Some(dir) = work.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if dir == root => return Err(e),
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if kind.is_dir() {
                work.push(path);
            } else if kind.is_file() || (link_files && kind.is_symlink() && path.is_file()) {
                let list = match name.as_str() {
                    "config.json" => &mut found.1,
                    "model.safetensors" => &mut found.2,
                    s if s.ends_with(".gguf") => &mut found.0,
                    _ => continue,
                };
                if let Ok(rel) = path.strip_prefix(root) {
                    let name = rel.to_string_lossy();
                    list.push(if cfg!(windows) {
                        name.replace('\\', "/")
                    } else {
                        name.into_owned()
                    });
                }
            }
        }
    }
    found.0.sort_unstable();
    found.1.sort_unstable();
    found.2.sort_unstable();
    Ok(found)
}

fn shard(path: &str) -> Option<(&str, u32, u32)> {
    let (base, total) = path.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (stem, index) = base.rsplit_once('-')?;
    let parse = |s: &str| {
        if s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit()) {
            s.parse::<u32>().ok()
        } else {
            None
        }
    };
    Some((stem, parse(index)?, parse(total)?))
}

/// One representative per split GGUF, including incomplete copies. Never
/// allocate based on a shard count supplied by the filename.
pub fn gguf_sets(mut paths: Vec<String>) -> Vec<(String, bool)> {
    use std::collections::HashMap;
    paths.sort_unstable();
    paths.dedup();
    let mut groups = HashMap::new();
    let mut result = Vec::new();
    for path in &paths {
        let name = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
        if name.contains("mmproj") || name.starts_with("mtp-") {
            continue;
        }
        if let Some((stem, index, total)) = shard(path) {
            let (pos, count, valid) = groups.entry((stem, total)).or_insert_with(|| {
                result.push((path.clone(), false));
                (result.len() - 1, 0_u32, true)
            });
            *count += 1;
            *valid &= (1..=total).contains(&index);
            result[*pos].1 = *valid && *count == total;
        } else {
            result.push((path.clone(), true));
        }
    }
    result
}

/// First runnable request. Slots 0 and 1 are on-demand chat, higher slots are pinned.
/// Empty ID means idle. A nonempty slot with remaining space can batch another
/// bounded sequence. A large earlier request blocks smaller ones on that slot.
pub fn choose(queue: &[Ticket], slots: &[Slot], max_active: usize) -> Option<(usize, usize)> {
    let room = slots.iter().filter(|s| !s.0.is_empty()).count() < max_active;
    let mut blocked = vec![false; slots.len()];
    for (i, (id, target, tokens)) in queue.iter().enumerate() {
        if *target == -1 {
            let chat = &slots[..slots.len().min(2)];
            if room && !chat.iter().any(|slot| &slot.0 == id) {
                if let Some(j) = chat.iter().position(|s| s.0.is_empty()) {
                    return Some((i, j));
                }
            }
        } else if *target >= 2 {
            let j = *target as usize;
            let Some((active, available)) = slots.get(j) else {
                continue;
            };
            if blocked[j] {
                continue;
            }
            if (active.is_empty() && room) || (active == id && *tokens > 0 && tokens <= available) {
                return Some((i, j));
            }
            blocked[j] = true;
        }
    }
    None
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Clone, Copy)]
pub struct Plan {
    pub mode: Mode,
    pub passes: u32,
    pub latent_steps: u32,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Off,
    Loop,
    Coconut,
    Both,
}

impl Plan {
    pub fn parse(mode: &str, passes: u32, steps: u32) -> Result<Self, &'static str> {
        if !(2..=8).contains(&passes) || !(1..=16).contains(&steps) {
            return Err("loop_passes must be 2–8 and latent_steps must be 1–16");
        }
        let mode = match mode {
            "off" => Mode::Off,
            "loop" => Mode::Loop,
            "coconut" => Mode::Coconut,
            "both" => Mode::Both,
            _ => return Err("Unknown inference_mode"),
        };
        Ok(Self {
            mode,
            passes: if matches!(mode, Mode::Loop | Mode::Both) {
                passes
            } else {
                1
            },
            latent_steps: if matches!(mode, Mode::Coconut | Mode::Both) {
                steps
            } else {
                0
            },
        })
    }
}

/// Size a per-worker prompt cache, independently of the KV context length.
/// The specialized recipe is selected only after hardware and model checks.
pub fn profile(name: &str, ctx: u64, memory_mib: u64) -> Result<Value, &'static str> {
    let memory = if memory_mib == 0 { 4096 } else { memory_mib };
    let limit = (memory / 32).clamp(32, 1024);
    let batch = ctx.min(if memory >= 16384 { 4096 } else { 2048 });
    let ubatch = batch.min(if memory >= 16384 { 2048 } else { 512 });
    match name {
        "off" => Ok(json!({})),
        "basinkv" => launch::basin(ctx, memory),
        "memory" => Ok(
            json!({"cache_mib":limit.min(128),"ubatch_size":ctx.min(256),
                              "cache_type_k":"q8_0","cache_type_v":"q8_0","flash_attn":"on"}),
        ),
        "prefill" => Ok(json!({"cache_mib":limit,"batch_size":batch,"ubatch_size":ubatch})),
        "repeat" => {
            Ok(json!({"cache_mib":limit,"spec_type":"ngram-mod","n_match":8,"n_min":2,"n_max":8}))
        }
        _ => Err("Unsupported optimization profile"),
    }
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use pyo3::{exceptions::PyValueError, prelude::*};
    use std::path::PathBuf;

    #[pyfunction(name = "scan")]
    fn scan_py(py: Python<'_>, root: PathBuf, link_files: bool) -> PyResult<Files> {
        Ok(py.detach(|| scan(&root, link_files))?)
    }

    #[pyfunction(name = "gguf_sets")]
    fn sets_py(py: Python<'_>, paths: Vec<String>) -> Vec<(String, bool)> {
        py.detach(|| gguf_sets(paths))
    }

    #[pyfunction(name = "choose")]
    fn choose_py(
        queue: Vec<Ticket>,
        slots: Vec<Slot>,
        max_active: usize,
    ) -> Option<(usize, usize)> {
        choose(&queue, &slots, max_active)
    }

    #[pyfunction(name = "profile")]
    fn profile_py(name: &str, ctx: u64, memory_mib: u64) -> PyResult<String> {
        Ok(profile(name, ctx, memory_mib)
            .map_err(PyValueError::new_err)?
            .to_string())
    }

    #[pyfunction(name = "plan")]
    fn plan_py(name: &str, passes: u32, steps: u32) -> PyResult<(u32, u32)> {
        let plan = Plan::parse(name, passes, steps).map_err(PyValueError::new_err)?;
        Ok((plan.passes, plan.latent_steps))
    }

    #[pyfunction(name = "gguf_header")]
    fn header_py(py: Python<'_>, path: PathBuf) -> PyResult<String> {
        Ok(py.detach(|| metadata::read(&path))?.to_string())
    }

    #[pyfunction(name = "q1_blocks")]
    fn q1_py<'py>(
        py: Python<'py>,
        data: &[u8],
        rows: usize,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let bytes = py
            .detach(|| q1_blocks(data, rows))
            .map_err(PyValueError::new_err)?;
        Ok(pyo3::types::PyBytes::new(py, &bytes))
    }

    #[pyfunction(name = "native_flags")]
    fn flags_py(backend: &str, options: &str) -> PyResult<Vec<String>> {
        let opts: Value =
            serde_json::from_str(options).map_err(|e| PyValueError::new_err(e.to_string()))?;
        launch::flags(backend, &opts).map_err(PyValueError::new_err)
    }

    #[pymodule]
    fn lmengine_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("API_VERSION", 5)?;
        m.add_function(wrap_pyfunction!(request::generation, m)?)?;
        m.add_function(wrap_pyfunction!(sets_py, m)?)?;
        m.add_function(wrap_pyfunction!(flags_py, m)?)?;
        m.add_function(wrap_pyfunction!(header_py, m)?)?;
        m.add_function(wrap_pyfunction!(q1_py, m)?)?;
        m.add_function(wrap_pyfunction!(scan_py, m)?)?;
        m.add_function(wrap_pyfunction!(choose_py, m)?)?;
        m.add_function(wrap_pyfunction!(profile_py, m)?)?;
        m.add_function(wrap_pyfunction!(plan_py, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_files_only_allocate_for_real_files() {
        let input = [
            "big-00002-of-99999.gguf",
            "x/猫-00002-of-00002.gguf",
            "x/猫-00001-of-00002.gguf",
            "x/猫-00002-of-00002.gguf",
            "zero-00000-of-00001.gguf",
            "MTP-test.gguf",
            "test-MMproj.gguf",
        ];
        let sets = gguf_sets(input.into_iter().map(str::to_owned).collect());
        assert_eq!(
            sets,
            vec![
                ("big-00002-of-99999.gguf".into(), false),
                ("x/猫-00001-of-00002.gguf".into(), true),
                ("zero-00000-of-00001.gguf".into(), false)
            ]
        );
    }
    #[test]
    fn q1_signs_and_padding() {
        let out = q1_blocks(&[0, 255, 1, 128, 1, 1, 0, 0], 2).unwrap();
        assert_eq!(out.len(), 36);
        assert_eq!(&out[..6], &[0, 60, 255, 0, 254, 127]);
        assert_eq!(&out[6..18], &[255; 12]);
        assert_eq!(&out[18..24], &[0, 60, 254, 254, 255, 255]);
        assert!(q1_blocks(&[], 0).is_err());
        assert!(q1_blocks(&[0; 7], 1).is_err());
    }
    #[test]
    fn queue_obeys_cache_budget_and_fifo() {
        let slots = [
            ("x".into(), 0),
            ("".into(), 0),
            ("a".into(), 10),
            ("b".into(), 8),
        ];
        let queue = [("a".into(), 2, 11), ("a".into(), 2, 3), ("b".into(), 3, 8)];
        assert_eq!(choose(&queue, &slots, 3), Some((2, 3)));
        assert_eq!(choose(&queue[..2], &slots, 3), None);
        assert_eq!(choose(&[("a".into(), 2, 0)], &slots, 3), None);
        assert_eq!(choose(&[("y".into(), -1, 0)], &slots, 3), None);
        assert_eq!(choose(&[("y".into(), -1, 0)], &slots, 4), Some((0, 1)));
        assert_eq!(choose(&[("x".into(), -1, 0)], &slots, 4), None);
    }
    #[test]
    fn plans_are_bounded() {
        assert_eq!(
            Plan::parse("both", 2, 1).unwrap(),
            Plan {
                mode: Mode::Both,
                passes: 2,
                latent_steps: 1
            }
        );
        assert_eq!(Plan::parse("off", 2, 1).unwrap().passes, 1);
        assert!(Plan::parse("both", 9, 1).is_err());
        assert!(Plan::parse("loop", 2, 0).is_err());
        assert!(Plan::parse("looping", 2, 1).is_err());
        assert!(profile("freeform", 128, 0).is_err());
        assert_eq!(profile("memory", 512, 0).unwrap()["cache_mib"], 128);
    }
}
