//! Translate normalized settings directly between Python dictionaries. The
//! gateway keeps ownership of messages, credentials and model placement.
use pyo3::{prelude::*, types::PyDict};

/// Map an inference request without serializing the user's messages a second time.
#[pyfunction]
#[pyo3(signature = (params, backend, context=None, prompt=None))]
pub fn generation<'py>(
    params: &Bound<'py, PyDict>,
    backend: &str,
    context: Option<i64>,
    prompt: Option<i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = params.py();
    let out = PyDict::new(py);
    let mlx = backend == "mlx";
    let native = !matches!(backend, "mlx" | "hf" | "torch" | "coconut");
    let last_n = if mlx {
        params
            .get_item("repeat_last_n")?
            .map(|x| x.extract::<Option<i64>>())
            .transpose()?
            .flatten()
    } else {
        None
    };
    let xtc = mlx
        && params
            .get_item("xtc_probability")?
            .is_some_and(|x| x.extract::<f64>().is_ok_and(|v| v > 0.0));
    for (key, value) in params.iter() {
        if value.is_none() {
            continue;
        }
        let name = key.extract::<&str>()?;
        match name {
            "max_tokens" if mlx && value.eq(-1)? => {
                let left = context.map_or(4096, |ctx| ctx.saturating_sub(prompt.unwrap_or(0)));
                out.set_item(name, left.max(1))?;
            }
            "seed" if mlx && value.lt(0)? => {}
            "max_tokens" | "seed" | "temperature" | "top_p" | "top_k" | "min_p" => {
                out.set_item(key, value)?;
            }
            "stop" if value.is_truthy()? => out.set_item(name, value.call_method0("copy")?)?,
            "enable_thinking" => {
                let kwargs = PyDict::new(py);
                kwargs.set_item(name, value.is_truthy()?)?;
                out.set_item("chat_template_kwargs", kwargs)?;
            }
            "repeat_penalty" | "presence_penalty" | "frequency_penalty" if mlx => {
                let penalty = value.extract::<f64>()?;
                let (penalty_key, size_key) = match name {
                    "repeat_penalty" if penalty == 1.0 || last_n == Some(0) => continue,
                    "repeat_penalty" => ("repetition_penalty", "repetition_context_size"),
                    _ if penalty == 0.0 => continue,
                    "presence_penalty" => ("presence_penalty", "presence_context_size"),
                    _ => ("frequency_penalty", "frequency_context_size"),
                };
                out.set_item(penalty_key, penalty)?;
                if let Some(n) = last_n.filter(|n| *n > 0) {
                    out.set_item(size_key, n)?;
                }
            }
            "xtc_probability" | "xtc_threshold" if xtc => {
                out.set_item(name, value.extract::<f64>()?)?
            }
            // llama-server needs a concrete window instead of the UI's -1.
            "repeat_last_n" | "dry_penalty_last_n" if native && value.eq(-1)? => {
                if let Some(n) = context {
                    out.set_item(name, n)?;
                }
            }
            "repeat_penalty" | "presence_penalty" | "frequency_penalty" | "repeat_last_n"
                if !mlx =>
            {
                out.set_item(key, value)?;
            }
            "n_keep" | "typical_p" | "dry_multiplier" | "dry_base" | "dry_allowed_length"
            | "dry_penalty_last_n" | "xtc_probability" | "xtc_threshold" | "mirostat"
            | "mirostat_tau" | "mirostat_eta"
                if native =>
            {
                out.set_item(key, value)?
            }
            _ => {}
        }
    }
    Ok(out)
}
