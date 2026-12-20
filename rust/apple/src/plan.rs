//! Model-aware planning for shared memory. Estimate KV storage separately from
//! weights, scratch buffers and the hybrid layers' fixed-size recurrent state.
use pyo3::{exceptions::PyValueError, prelude::*};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
};

struct Geometry {
    arch: String,
    limit: u64,
    layers: u64,
    heads: u64,
    k: u64,
    v: u64,
    index_dim: u64,
    ratio: u64,
}

fn number(v: &Value, key: &str) -> u64 {
    v[key].as_u64().unwrap_or(0)
}

impl Geometry {
    fn read(path: &Path, backend: &str) -> Result<Self, String> {
        if backend == "metal" {
            let cfg = lmengine_core::metadata::read(path).map_err(|e| e.to_string())?;
            let arch = cfg["general.architecture"]
                .as_str()
                .ok_or("Missing GGUF architecture")?;
            let field = |k: &str| number(&cfg, &format!("{arch}.{k}"));
            let heads = field("attention.head_count");
            let dim = field("embedding_length").checked_div(heads).unwrap_or(0);
            let or = |x, default| if x == 0 { default } else { x };
            return Ok(Self {
                arch: arch.into(),
                limit: field("context_length"),
                // Conservative upper bound when GGUF omits the hybrid layer map.
                layers: field("block_count"),
                heads: or(field("attention.head_count_kv"), heads),
                k: or(field("attention.key_length"), dim),
                v: or(field("attention.value_length"), dim),
                index_dim: 0,
                ratio: 0,
            });
        }
        if backend != "mlx" {
            return Err("Choose metal or mlx. Use the existing launcher for CUDA.".into());
        }
        let raw = fs::read(path.join("config.json")).map_err(|e| e.to_string())?;
        let config: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        let cfg = config.get("text_config").unwrap_or(&config);
        let arch = config["model_type"]
            .as_str()
            .ok_or("Missing MLX model_type")?;
        let field = |k: &str| number(cfg, k);
        let heads = field("num_attention_heads");
        let dim = if field("head_dim") > 0 {
            field("head_dim")
        } else {
            field("hidden_size").checked_div(heads).unwrap_or(0)
        };
        let layers = cfg["layer_types"]
            .as_array()
            .filter(|a| !a.is_empty())
            .map(|a| {
                a.iter()
                    .filter(|t| t.as_str() != Some("linear_attention"))
                    .count() as u64
            })
            .unwrap_or(field("num_hidden_layers"));
        Ok(Self {
            arch: arch.into(),
            limit: field("max_position_embeddings").max(field("n_positions")),
            layers,
            heads: cfg["num_key_value_heads"].as_u64().unwrap_or(heads),
            k: dim,
            v: dim,
            index_dim: field("indexer_head_dim"),
            ratio: field("indexer_compress_ratio"),
        })
    }
    fn bytes(&self, tokens: u64, bits: u64, metal: bool) -> Result<u64, &'static str> {
        let group = if metal { 32 } else { 64 };
        if [self.k, self.v]
            .iter()
            .any(|d| *d == 0 || *d > 16384 || *d % group != 0)
            || !(1..=4096).contains(&self.layers)
            || !(1..=4096).contains(&self.heads)
            || self.index_dim > 16384
        {
            return Err("Incompatible or unknown KV geometry for the requested quantization");
        }
        // GGML q4_0/q8_0 use one half scale per 32 values. MLX affine
        // uses a half scale and bias per 64. Round up to full allocation steps.
        let rows = tokens.next_multiple_of(256);
        let row = (self.k + self.v) * self.heads * (bits * 2 + 1) / 16;
        let index = if self.index_dim > 0 {
            2 * self.index_dim * (rows + rows.div_ceil(self.ratio.max(1))) + 8 * rows
        } else {
            0
        };
        (row * rows + index)
            .checked_mul(self.layers)
            .ok_or("KV capacity overflow")
    }
}

fn cache_bits(name: &str) -> Result<u64, &'static str> {
    let mut bits = 0;
    for part in name.split('+') {
        match part {
            "basinkv" if bits != 8 => bits = 4,
            "memory" if bits != 4 => bits = 8,
            "basinkv" | "memory" => return Err("Q8 KV cache and BasinKV are mutually exclusive"),
            "repeat" | "prefill" => (),
            "off" if name == "off" => (),
            _ => return Err("Invalid Apple optimization selection"),
        }
    }
    Ok(bits)
}

fn build(
    backend: &str,
    name: &str,
    ctx: u64,
    ram: u64,
    budget: u64,
    g: &Geometry,
) -> Result<Value, &'static str> {
    if !(128..=1_048_576).contains(&ctx) || (g.limit != 0 && ctx > g.limit) {
        return Err("Choose a context from 128 to 1048576 within the model's native limit");
    }
    if !(1024..=16_777_216).contains(&ram) || budget > ram {
        return Err("Invalid unified memory or KV budget");
    }
    let metal = backend == "metal";
    let bits = cache_bits(name)?;
    let repeat = name.split('+').any(|s| s == "repeat");
    let prefill = name.split('+').any(|s| s == "prefill");
    if bits == 0 && budget != 0 {
        return Err("--kv-mib applies only to basinkv and memory profiles");
    }
    let limit = if budget == 0 { ram / 4 } else { budget };
    let estimate = if bits > 0 {
        g.bytes(ctx, bits, metal)?.div_ceil(1 << 20)
    } else {
        0
    };
    if bits > 0 && estimate > limit {
        return Err("KV estimate exceeds budget. Reduce --ctx-size or increase --kv-mib.");
    }
    let mut settings = if bits == 4 {
        let step = if ctx > 32768 || ram < 16384 { 256 } else { 512 };
        json!({"batch_size":step, "ubatch_size":step, "cache_mib":0,
               "flash_attn":"on","cache_type_k":"q4_0","cache_type_v":"q4_0",
               "load_mode":"mmap","ctx_shift":false})
    } else {
        lmengine_core::profile(if bits == 8 { "memory" } else { "off" }, ctx, ram)?
    };
    // Preserve the cache format and its memory limits when adding other options.
    for (enabled, key) in [(repeat, "repeat"), (prefill, "prefill")] {
        if enabled {
            let extra = lmengine_core::profile(key, ctx, ram)?;
            for (field, value) in extra.as_object().ok_or("Invalid optimization plan")? {
                if field != "cache_mib" || settings[field].is_null() {
                    settings[field] = value.clone();
                }
            }
        }
    }
    let mut plan = json!({"backend":backend, "architecture":g.arch,"profile":name,
        "context":ctx, "kv_bits":bits, "kv_estimate_mib":(bits>0).then_some(estimate),
        "kv_budget_mib":(bits>0).then_some(limit),
        "ngram":repeat, "tuned_prefill":prefill});
    if metal {
        settings["kv_offload"] = json!(true);
        let mut flags = lmengine_core::launch::flags("metal", &settings)?;
        if bits == 4 {
            // One context, so no hidden multiplication of the memory budget.
            let n = flags
                .iter()
                .position(|s| s == "--parallel")
                .ok_or("Missing parallel flag")?;
            flags[n + 1] = "1".into();
        }
        plan["flags"] = json!(flags);
    } else {
        let step = settings["ubatch_size"].as_u64().unwrap_or(256);
        // Chunking bounds the indexer's score matrix for long QSA prompts.
        let bound = if g.index_dim > 0 {
            let blocks = ctx.div_ceil(g.ratio.max(1));
            (64 * 1024 * 1024 / (blocks * 4 * 8)).clamp(1, 512)
        } else {
            2048
        };
        plan["prefill"] = json!(ctx.min(step).min(bound));
        plan["prefill_max"] = json!(ctx.min(step).min(if g.index_dim > 0 { 512 } else { 2048 }));
        plan["index_ratio"] = json!(g.ratio.max(1));
        plan["sparse"] = json!(bits > 0 && g.index_dim > 0 && g.arch.starts_with("qwen4"));
    }
    Ok(plan)
}

// A shared MLX worker grows the KV cache on demand. Size its maximum
// window once, independently of any particular client's smaller window.
fn fit(g: &Geometry, ctx: u64, bits: u64, budget: u64) -> Result<u64, &'static str> {
    let (mut lo, mut hi) = (0, ctx);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if g.bytes(mid, bits, false)?.div_ceil(1 << 20) <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo < 128 {
        return Err("Insufficient unified memory for a 128 token KV cache");
    }
    Ok(lo)
}

#[pyfunction]
#[pyo3(signature = (backend, name, ctx, ram, kv_mib, model, auto_fit=false))]
pub fn profile(
    backend: &str,
    name: &str,
    ctx: u64,
    ram: u64,
    kv_mib: u64,
    model: PathBuf,
    auto_fit: bool,
) -> PyResult<String> {
    let g = Geometry::read(&model, backend).map_err(PyValueError::new_err)?;
    let bits = cache_bits(name).map_err(PyValueError::new_err)?;
    let ctx = if auto_fit && backend == "mlx" && bits > 0 {
        let budget = if kv_mib == 0 { ram / 4 } else { kv_mib };
        fit(&g, ctx.min(1_048_576), bits, budget).map_err(PyValueError::new_err)?
    } else {
        ctx
    };
    build(backend, name, ctx, ram, kv_mib, &g)
        .map(|v| v.to_string())
        .map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn geometry() -> Geometry {
        Geometry {
            arch: "qwen4_moe".into(),
            limit: 1048576,
            layers: 10,
            heads: 2,
            k: 256,
            v: 256,
            index_dim: 128,
            ratio: 4,
        }
    }
    #[test]
    fn combined_apple_profiles_preserve_cache_and_drafting() {
        for (cache, bits) in [("memory", 8), ("basinkv", 4)] {
            let name = format!("repeat+prefill+{cache}");
            let p = build("mlx", &name, 65536, 32768, 0, &geometry()).unwrap();
            assert_eq!(p["kv_bits"], bits);
            assert_eq!(p["ngram"], true);
            assert_eq!(p["prefill_max"], 512);
            let p = build("metal", &name, 8192, 32768, 0, &geometry()).unwrap();
            let flags = p["flags"].as_array().unwrap();
            for value in ["ngram-mod", "2048", &format!("q{bits}_0")] {
                assert!(flags.contains(&json!(value)));
            }
        }
        assert!(cache_bits("memory+basinkv").is_err());
        assert!(cache_bits("off+repeat").is_err());
    }
    #[test]
    fn apple_flags_are_distinct_from_cuda() {
        let p = build("metal", "basinkv", 8192, 32768, 0, &geometry()).unwrap();
        let flags = p["flags"].as_array().unwrap();
        assert!(flags.windows(2).any(|x| x[0] == "-ctk" && x[1] == "q4_0"));
        assert!(flags.windows(2).any(|x| x[0] == "-ctv" && x[1] == "q4_0"));
        assert!(!flags
            .iter()
            .any(|v| v == "--kv-host-mib" || v == "nvfp4" || v == "--moe-cache-mib"));
        let mut original = lmengine_core::profile("basinkv", 65536, 32768).unwrap();
        original["optimization"] = json!("basinkv");
        assert!(lmengine_core::launch::flags("cuda", &original)
            .unwrap()
            .contains(&"--kv-hot-mib".into()));
        assert!(lmengine_core::launch::flags("metal", &original).is_err());
    }
    #[test]
    fn memory_and_context_bounds() {
        let g = geometry();
        assert_eq!(g.bytes(256, 4, false).unwrap(), (576 + 320 + 8) * 256 * 10);
        assert_eq!(g.bytes(257, 8, false).unwrap(), (1088 + 320 + 8) * 512 * 10);
        assert!(build("mlx", "basinkv", 65536, 32768, 64, &g).is_err());
        assert!(build("mlx", "memory", 0, 32768, 0, &g).is_err());
        let p = build("mlx", "basinkv", 524288, 32768, 0, &g).unwrap();
        assert_eq!(p["prefill"], 16);
        assert_eq!(p["sparse"], true);
        let fitted = fit(&g, 1_048_576, 8, 9216).unwrap();
        assert!(fitted < 1_048_576);
        assert!(build("mlx", "memory", fitted, 36864, 0, &g).is_ok());
        assert!(build("mlx", "memory", fitted + 1, 36864, 0, &g).is_err());
    }
}
