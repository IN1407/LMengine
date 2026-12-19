//! Loopback GGUF worker for depth recurrence and continuous hidden-state feedback.
//! All contexts share one model. A request exclusively owns the contexts until
//! it finishes or its response stream is dropped.
mod native;
mod stream;
use lmengine_core::{Mode, Plan};
use native::{Input, Session};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ffi::CString;
use std::io::Read;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Request, Response, Server};

type Result<T> = std::result::Result<T, String>;
const MAX_BODY: u64 = 4 * 1024 * 1024;

struct Config {
    path: String,
    alias: String,
    context: usize,
    batch: usize,
    plan: Plan,
    port: u16,
    options: Value,
    probe: Option<Vec<i32>>,
    continuation: Vec<i32>,
}

fn ids(s: &str) -> Result<Vec<i32>> {
    s.split(',')
        .map(|t| t.parse().map_err(|_| "Invalid probe token IDs".to_owned()))
        .collect()
}

fn integer(
    args: &mut HashMap<String, String>,
    flag: &str,
    default: usize,
    low: usize,
    high: usize,
) -> Result<usize> {
    let Some(value) = args.remove(flag) else {
        return Ok(default);
    };
    value
        .parse()
        .ok()
        .filter(|x| (low..=high).contains(x))
        .ok_or_else(|| format!("{flag} must be in {low}..={high}"))
}

impl Config {
    fn parse(mut argv: impl Iterator<Item = String>) -> Result<Self> {
        let mut args = HashMap::new();
        while let Some(flag) = argv.next() {
            let value = argv
                .next()
                .ok_or_else(|| format!("Missing value for {flag}"))?;
            if args.insert(flag.clone(), value).is_some() {
                return Err(format!("Repeated argument {flag}"));
            }
        }
        let path = args.remove("--model").ok_or("Missing --model")?;
        let alias = args.remove("--alias").unwrap_or_else(|| "local".into());
        let host = args.remove("--host").unwrap_or_else(|| "127.0.0.1".into());
        if host != "127.0.0.1" {
            return Err("Only loopback binding is supported".into());
        }
        let port = integer(&mut args, "--port", 8080, 1, 65535)? as u16;
        let context = integer(&mut args, "--ctx-size", 4096, 2, 1048576)?;
        let batch = integer(&mut args, "--batch-size", 128, 1, 512)?.min(context);
        let threads = integer(
            &mut args,
            "--threads",
            std::thread::available_parallelism().map_or(4, |n| n.get().min(8)),
            1,
            1024,
        )?;
        let mode = args
            .remove("--inference-mode")
            .unwrap_or_else(|| "off".into());
        let plan = Plan::parse(
            &mode,
            integer(&mut args, "--loop-passes", 2, 2, 8)? as u32,
            integer(&mut args, "--latent-steps", 1, 1, 16)? as u32,
        )?;
        let gpu = match args.remove("--gpu-layers").as_deref() {
            Some("auto") => -1,
            Some(n) => n
                .parse::<i32>()
                .ok()
                .filter(|&n| n >= 0)
                .ok_or("Invalid GPU layer count")?,
            None => 0,
        };
        let mut options: Value =
            serde_json::from_str(&args.remove("--load-options").unwrap_or_else(|| "{}".into()))
                .map_err(|_| "Invalid load options")?;
        if !options.is_object()
            || !matches!(
                options
                    .get("load_mode")
                    .and_then(Value::as_str)
                    .unwrap_or("auto"),
                "auto" | "mmap" | "mlock" | "mmap+mlock" | "none" | "dio"
            )
        {
            return Err("Invalid model load mode".into());
        }
        options["threads"] = json!(threads);
        options["gpu"] = json!(gpu);
        let probe = args.remove("--probe").as_deref().map(ids).transpose()?;
        let continuation = args
            .remove("--continuation")
            .as_deref()
            .map(ids)
            .transpose()?
            .unwrap_or_default();
        if !args.is_empty() {
            return Err(format!("Unknown worker options {:?}", args.keys()));
        }
        Ok(Self {
            path,
            alias,
            port,
            context,
            batch,
            plan,
            options,
            probe,
            continuation,
        })
    }

    fn settings(&self) -> Value {
        let mut result = self.options.clone();
        result["context"] = json!(self.context);
        result["batch"] = json!(self.batch);
        result["passes"] = json!(self.plan.passes);
        result
    }

    fn inference(&self) -> Value {
        let mut plan = json!(self.plan);
        plan["experimental"] = json!(self.plan.mode != Mode::Off);
        plan
    }
}

struct Decoder {
    model: Session,
    config: Config,
    hidden: Vec<f32>,
    scratch: Vec<f32>,
    position: usize,
}

impl Decoder {
    /// Each pass sees the exact same position range and owns a separate cache.
    /// Only the last pass can drop the earlier rows of a prefill chunk.
    fn advance(&mut self, ids: Option<&[i32]>) -> Result<()> {
        for i in 0..self.config.plan.passes {
            let input = match ids {
                Some(tokens) if i == 0 => Input::Tokens(tokens),
                _ => Input::Hidden(&self.hidden),
            };
            self.model.decode(
                i,
                self.position,
                input,
                i + 1 != self.config.plan.passes,
                &mut self.scratch,
            )?;
            std::mem::swap(&mut self.hidden, &mut self.scratch);
        }
        self.position += ids.map_or(1, |x| x.len());
        Ok(())
    }

    fn prefill(&mut self, tokens: &[i32]) -> Result<()> {
        self.position = 0;
        for chunk in tokens.chunks(self.config.batch) {
            self.advance(Some(chunk))?;
        }
        for _ in 0..self.config.plan.latent_steps {
            self.advance(None)?;
        }
        Ok(())
    }

    /// Deterministic numerical probe for GGUFs including tokenizer-free test fixtures.
    fn probe(&mut self, tokens: &[i32]) -> Result<Value> {
        self.prefill(tokens)?;
        let mut trace = vec![self.model.logits()?];
        for id in self.config.continuation.clone() {
            self.advance(Some(&[id]))?;
            trace.push(self.model.logits()?);
        }
        Ok(json!({"inference": self.config.inference(), "logits":trace, "positions":self.position}))
    }

    fn handle(&mut self, request: &mut Option<Request>) -> Result<Value> {
        let req = request.as_mut().ok_or("Missing request")?;
        match (req.method(), req.url()) {
            (&Method::Get, "/health") => {
                return Ok(json!({"status":"ok","inference":self.config.inference()}))
            }
            (&Method::Get, "/v1/models") => {
                return Ok(
                    json!({"object":"list","data":[{"id":self.config.alias,"object":"model"}]}),
                )
            }
            (
                &Method::Post,
                "/apply-template" | "/tokenize" | "/detokenize" | "/v1/chat/completions",
            ) => (),
            _ => return Err("Unknown worker endpoint".into()),
        }
        let mut bytes = Vec::new();
        req.as_reader()
            .take(MAX_BODY + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() as u64 > MAX_BODY {
            return Err("Request exceeds 4 MiB".into());
        }
        let body: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if !body.is_object() {
            return Err("Expected a JSON object".into());
        }
        if req.url() == "/tokenize" {
            let content = body["content"].as_str().ok_or("Missing content")?;
            let tokens = self.model.tokenize(
                content,
                body["add_special"].as_bool().unwrap_or(false),
                body["parse_special"].as_bool().unwrap_or(false),
            )?;
            return Ok(json!({"tokens": tokens}));
        }
        if req.url() == "/detokenize" {
            let tokens: Vec<i32> =
                serde_json::from_value(body["tokens"].clone()).map_err(|_| "Expected token IDs")?;
            let mut content = vec![];
            for id in tokens {
                content.extend(self.model.piece(id)?);
                if content.len() > MAX_BODY as usize * 4 {
                    return Err("Decoded text exceeds 16 MiB".into());
                }
            }
            return Ok(json!({"content":String::from_utf8_lossy(&content)}));
        }
        let messages = body["messages"].as_array().ok_or("Missing messages")?;
        if messages.is_empty()
            || messages.iter().any(|m| {
                !matches!(m["role"].as_str(), Some("system" | "assistant" | "user"))
                    || !m["content"].is_string()
            })
        {
            return Err("Expected text chat messages".into());
        }
        let raw = CString::new(bytes).map_err(|_| "Invalid JSON bytes")?;
        let prompt = self.model.prompt(&raw)?;
        if req.url() == "/apply-template" {
            return Ok(json!({"prompt":prompt}));
        }
        let tokens = self.model.tokenize(&prompt, true, true)?;
        let used = tokens.len() + self.config.plan.latent_steps as usize;
        if used >= self.config.context {
            return Err(format!("Prompt plus latent positions use {used} tokens. Increase context beyond {} or shorten the prompt.",self.config.context));
        }
        let room = self.config.context - used;
        let limit = match body["max_tokens"].as_i64().unwrap_or(512) {
            -1 => room,
            n if n > 0 => room.min(n as usize),
            _ => return Err("max_tokens must be positive or -1".into()),
        };
        let mut output = stream::Text::new(&body["stop"])?;
        let start = Instant::now();
        self.model.begin(&raw, &tokens)?;
        self.prefill(&tokens)?;
        let first = Instant::now();
        let stream = body["stream"].as_bool().unwrap_or(false);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let mut event = json!({"id":format!("chatcmpl-{}",stamp.as_nanos()), "created":stamp.as_secs(),
            "model":self.config.alias,"object":if stream {"chat.completion.chunk"} else {"chat.completion"}});
        // Some templates open a reasoning span in the prompt, before the
        // first generated token. Keep the raw prompt and token IDs intact.
        for marker in ["<think>", "<thinking>", "<|channel>thought", "<|channel|>analysis<|message|>"] {
            if prompt.trim_end().ends_with(marker) {
                event["thinking_prefix"] = json!(marker);
                break;
            }
        }
        let mut sink = if stream {
            Some(stream::Events::start(
                request.take().ok_or("Missing stream")?,
                &event,
            )?)
        } else {
            None
        };
        let generated = self.generate(limit, &mut output, &mut sink);
        let (ids, finish) = match generated {
            Ok(result) => result,
            Err(err) => {
                if let Some(sink) = &mut sink {
                    sink.send(&json!({"error":{"message":err}}))?;
                    sink.finish()?;
                }
                return Err(err);
            }
        };
        let elapsed = start.elapsed().as_secs_f64().max(1e-9);
        let decode = first.elapsed().as_secs_f64().max(1e-9);
        let prefill = first.duration_since(start).as_secs_f64().max(1e-9);
        event["timings"] = json!({"prompt_n":tokens.len(),"predicted_n":ids.len(),
            "prompt_ms":prefill*1000.0, "prompt_per_second":tokens.len() as f64/prefill,
            "predicted_per_second":ids.len().saturating_sub(1) as f64/decode,
            "predicted_ms":decode*1000.0,"total_ms":elapsed*1000.0});
        event["inference"] = self.config.inference();
        if !stream || body["stream_options"]["include_usage"] == true {
            event["usage"] = json!({"prompt_tokens":tokens.len(),"completion_tokens":ids.len(),
                                    "total_tokens":tokens.len()+ids.len()});
        }
        if body["include_raw"] == true {
            event["raw"] = json!({"prompt":prompt,"response_token_ids":ids,"response":output.raw(),
                "note":format!("{} pass(es) per position, {} continuous latent positions without printable token IDs.",
                    self.config.plan.passes, self.config.plan.latent_steps)});
        }
        if let Some(mut sink) = sink {
            event["choices"] = json!([{"index":0,"delta":{},"finish_reason":finish}]);
            sink.send(&event)?;
            sink.finish()?;
        } else {
            event["choices"] = json!([{"index":0,"message":{"role":"assistant","content":output.content()},"finish_reason":finish}]);
        }
        Ok(event)
    }

    fn generate(
        &mut self,
        limit: usize,
        output: &mut stream::Text,
        sink: &mut Option<stream::Events>,
    ) -> Result<(Vec<i32>, &'static str)> {
        let mut ids = Vec::new();
        let mut finish = "length";
        for index in 0..limit {
            let (id, end) = self.model.sample()?;
            ids.push(id);
            let piece = self.model.piece(id)?;
            let (delta, stopped) = output.push(&piece, end, index + 1 == limit);
            if let Some(sink) = sink {
                if !delta.is_empty() {
                    sink.delta(&delta)?;
                }
            }
            if end || stopped {
                finish = "stop";
                break;
            }
            if index + 1 < limit {
                self.advance(Some(&[id]))?;
            }
        }
        Ok((ids, finish))
    }
}

fn run() -> Result<()> {
    let config = Config::parse(std::env::args().skip(1))?;
    let model = Session::open(&config)?;
    let mut decoder = Decoder {
        config,
        model,
        hidden: vec![],
        scratch: vec![],
        position: 0,
    };
    if let Some(tokens) = decoder.config.probe.take() {
        println!("{}", decoder.probe(&tokens)?);
        return Ok(());
    }
    let server = Server::http(("127.0.0.1", decoder.config.port)).map_err(|e| e.to_string())?;
    for req in server.incoming_requests() {
        let mut request = Some(req);
        let result = decoder.handle(&mut request);
        if let Some(req) = request {
            let (status, value) = match result {
                Ok(v) => (200, v),
                Err(msg) => (400, json!({"error":{"message":msg}})),
            };
            let _ = req.respond(
                Response::from_string(value.to_string())
                    .with_status_code(status)
                    .with_header(Header::from_bytes("Content-Type", "application/json").unwrap()),
            );
        }
    }
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("lmengine-gguf: {message}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config(args: &str) -> Result<Config> {
        Config::parse(
            format!("--model local {args}")
                .split_whitespace()
                .map(str::to_string),
        )
    }
    #[test]
    fn reject_remote_and_unbounded_options() {
        for args in [
            "--host 0.0.0.0",
            "--loop-passes 999",
            "--ctx-size 0",
            "--port 70000",
            "--model x",
            "--other y",
        ] {
            assert!(config(args).is_err());
        }
        assert_eq!(
            config("--ctx-size 8 --inference-mode both").unwrap().batch,
            8
        );
    }
}
