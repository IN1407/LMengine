//! Bounded GGUF v2/v3 header reader. Skip tokenizer arrays and tensor data.
//! Weight loading and authoritative validation belong to the inference backend.
use serde_json::{json, Map, Value};
use std::{
    fs::File,
    io::{self, BufReader, Read},
    path::Path,
};

struct Header {
    input: BufReader<File>,
    remaining: u64,
    be: bool,
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Malformed or unsupported GGUF header",
    )
}

impl Header {
    fn reserve(&mut self, n: u64) -> io::Result<()> {
        self.remaining = self.remaining.checked_sub(n).ok_or_else(invalid)?;
        Ok(())
    }
    fn skip(&mut self, n: u64) -> io::Result<()> {
        self.reserve(n)?;
        self.input
            .seek_relative(n.try_into().map_err(|_| invalid())?)
    }
    fn int(&mut self, n: usize) -> io::Result<u64> {
        self.reserve(n as u64)?;
        let mut bytes = [0; 8];
        self.input.read_exact(&mut bytes[..n])?;
        if self.be {
            bytes[..n].reverse();
        }
        Ok(u64::from_le_bytes(bytes))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.int(8)?;
        if n > 4096 {
            return Err(invalid());
        }
        self.reserve(n)?;
        let mut buf = vec![0; n as usize];
        self.input.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|_| invalid())
    }
    fn skip_values(&mut self, ty: u64, n: u64) -> io::Result<()> {
        match ty {
            8 if n <= 8_388_608 => {
                for _ in 0..n {
                    let len = self.int(8)?;
                    self.skip(len)?;
                }
                Ok(())
            }
            _ => self.skip(size(ty)?.checked_mul(n).ok_or_else(invalid)?),
        }
    }
}

fn size(ty: u64) -> io::Result<u64> {
    match ty {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(invalid()),
    }
}

pub fn read(path: &Path) -> io::Result<Value> {
    let file = File::open(path)?;
    let mut h = Header {
        remaining: file.metadata()?.len(),
        input: BufReader::with_capacity(131072, file),
        be: false,
    };
    if h.int(4)? != u32::from_le_bytes(*b"GGUF") as u64 {
        return Err(invalid());
    }
    let version = h.int(4)? as u32;
    if matches!(version.swap_bytes(), 2 | 3) {
        h.be = true;
    } else if !matches!(version, 2 | 3) {
        return Err(invalid());
    }
    let tensors = h.int(8)?;
    let entries = h.int(8)?;
    if tensors > 1_000_000 || entries > 1_000_000 {
        return Err(invalid());
    }
    let mut values = Map::new();
    for _ in 0..entries {
        let key = h.string()?;
        let ty = h.int(4)?;
        if ty == 9 {
            let element = h.int(4)?;
            let n = h.int(8)?;
            h.skip_values(element, n)?;
        } else if key == "general.architecture" && ty == 8 {
            values.insert(key, json!(h.string()?));
        } else if matches!(ty, 0..=5 | 7 | 10 | 11)
            && matches!(
                key.rsplit('.').next(),
                Some(
                    "context_length"
                        | "expert_count"
                        | "expert_used_count"
                        | "n_routed_experts"
                        | "num_experts_per_tok"
                        | "embedding_length"
                        | "head_count"
                        | "head_count_kv"
                        | "key_length"
                        | "value_length"
                        | "block_count"
                        | "experimental"
                        | "file_type"
                        | "format_version"
                )
            )
        {
            let bytes = size(ty)? as usize;
            let val = h.int(bytes)?;
            if !matches!(ty, 1 | 3 | 5 | 11) || val < (1u64 << (bytes * 8 - 1)) {
                values.insert(key, json!(val));
            }
        } else {
            h.skip_values(ty, 1)?;
        }
    }
    let mut packed = false;
    for _ in 0..tensors {
        let name = h.string()?;
        packed |= name.contains(".lb_");
        let rank = h.int(4)?;
        if !(1..=4).contains(&rank) {
            return Err(invalid());
        }
        h.skip(rank * 8 + 12)?;
    }
    values.insert("packed".into(), json!(packed));
    Ok(Value::Object(values))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_truncated_and_oversized_headers() {
        let file =
            std::env::temp_dir().join(format!("lmengine-{}-truncated.gguf", std::process::id()));
        let mut header = b"GGUF\x03\0\0\0".to_vec();
        header.extend(0u64.to_le_bytes());
        header.extend(1u64.to_le_bytes());
        for length in [0, 32, u64::MAX] {
            std::fs::write(&file, [&header[..], &length.to_le_bytes()].concat()).unwrap();
            assert!(read(&file).is_err());
        }
        std::fs::remove_file(file).unwrap();
    }
}
