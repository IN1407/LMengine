//! Native worker policy. No executable names, model paths or arbitrary switches
//! come from the settings object. The gateway supplies those after capability checks.
use serde_json::{json, Value};

/// Release recipes for Qwen4-35B-A3B UD-IQ4_XS. The Python launcher verifies
/// the companion shard, optional bel-server executable and CUDA hardware.
pub fn basin(ctx: u64, ram: u64) -> Result<Value, &'static str> {
    if ram < 15 * 1024 {
        return Err("BasinKV requires at least 15 GiB of usable system RAM");
    }
    if !(512..=524288).contains(&ctx) {
        return Err("BasinKV context must be between 512 and 524288 tokens");
    }
    let long = ctx > 32768;
    let large = ctx > 262144;
    let batch = if long { 256 } else { 512 };
    let mut plan = json!({
        "cache_mib":0, "batch_size":batch, "ubatch_size":batch,
        "cache_type_k":"nvfp4", "cache_type_v":"nvfp4", "flash_attn":"on",
        "gpu_layers":99,"threads":6,"load_mode":"none",
        "kv_host_mib":if long {3072} else {256},
        "moe_cache_mib":if large {1024} else if long {2048} else {2800}
    });
    if long {
        plan["kv_hot_mib"] = json!(if large { 64 } else { 16 });
        plan["prefill_min_tokens"] = json!(32768);
    }
    Ok(plan)
}

const FLAGS: &[(&str, &str)] = &[
    ("threads", "-t"),
    ("batch_size", "-b"),
    ("ubatch_size", "-ub"),
    ("flash_attn", "-fa"),
    ("cache_type_k", "-ctk"),
    ("cache_type_v", "-ctv"),
    ("load_mode", "-lm"),
    ("rope_freq_base", "--rope-freq-base"),
    ("rope_freq_scale", "--rope-freq-scale"),
    ("cache_mib", "--cache-ram"),
    ("spec_type", "--spec-type"),
    ("n_match", "--spec-ngram-mod-n-match"),
    ("n_min", "--spec-ngram-mod-n-min"),
    ("n_max", "--spec-ngram-mod-n-max"),
    ("kv_host_mib", "--kv-host-mib"),
    ("kv_hot_mib", "--kv-hot-mib"),
    ("moe_cache_mib", "--moe-cache-mib"),
    ("prefill_min_tokens", "--prefill-min-tokens"),
];

pub fn flags(backend: &str, options: &Value) -> Result<Vec<String>, &'static str> {
    let opts = options.as_object().ok_or("Invalid launch options")?;
    let special = options["optimization"] == "basinkv";
    if special && backend != "cuda" {
        return Err("BasinKV requires a verified CUDA worker");
    }
    let mut args = vec!["--parallel".into(), if special { "1" } else { "2" }.into()];
    if special {
        args.extend(
            [
                "--lazy-mode",
                "on",
                "--no-warmup",
                "--fit",
                "off",
                "--n-cpu-moe",
                "25",
                "-ot",
                r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
                "--moe-cache-cpu-share",
                "0",
            ]
            .map(String::from),
        );
        if opts.contains_key("kv_hot_mib") {
            args.push("--kv-unified".into());
        }
    } else {
        args.extend(["--cont-batching", "--kv-unified"].map(String::from));
    }
    let gpu = if backend == "cpu" {
        "0".into()
    } else if let Some(n) = options["gpu_layers"].as_u64() {
        n.to_string()
    } else {
        "auto".into()
    };
    args.extend(["-ngl".into(), gpu]);
    for &(key, flag) in FLAGS {
        let Some(value) = opts.get(key) else {
            continue;
        };
        let arg = match value {
            Value::Number(n) => n.to_string(),
            Value::String(s) if !s.starts_with('-') => s.clone(),
            Value::Null => continue,
            _ => return Err("Invalid native launch argument"),
        };
        args.extend([flag.to_owned(), arg]);
    }
    for (key, yes, no) in [
        ("kv_offload", "-kvo", "-nkvo"),
        ("ctx_shift", "--context-shift", "--no-context-shift"),
    ] {
        if let Some(b) = options[key].as_bool() {
            args.push(if b { yes } else { no }.into());
        }
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_supported_argv_reaches_the_worker() {
        let mut opts = super::super::profile("repeat", 4096, 16384).unwrap();
        opts["gpu_layers"] = json!(12);
        opts["command"] = json!("untrusted");
        let args = flags("cpu", &opts).unwrap();
        assert!(args.windows(2).any(|pair| pair == ["-ngl", "0"]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["--spec-type", "ngram-mod"]));
        assert!(!args.contains(&"untrusted".to_owned()));
        opts["load_mode"] = json!("--host");
        assert!(flags("cpu", &opts).is_err());
    }
    #[test]
    fn basin_memory_tiers_are_bounded() {
        assert!(basin(524289, 16384).is_err());
        assert!(basin(16384, 8192).is_err());
        let mut plan = basin(524288, 16384).unwrap();
        plan["optimization"] = json!("basinkv");
        assert_eq!(plan["moe_cache_mib"], 1024);
        assert_eq!(plan["kv_hot_mib"], 64);
        assert!(flags("metal", &plan).is_err());
        let args = flags("cuda", &plan).unwrap();
        assert!(args.windows(2).any(|p| p == ["--parallel", "1"]));
        assert!(!args.contains(&"--cont-batching".to_owned()));
        assert_eq!(basin(32768, 16384).unwrap()["ubatch_size"], 512);
        assert_eq!(basin(32769, 16384).unwrap()["ubatch_size"], 256);
    }
}
