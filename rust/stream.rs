//! SSE with immediate flush and correct partial UTF-8 and stop-sequence handling.
use crate::Result;
use serde_json::{json, Value};
use std::io::Write;
use tiny_http::Request;

pub struct Events {
    writer: Box<dyn Write + Send>,
    base: Value,
}

impl Events {
    pub fn start(request: Request, base: &Value) -> Result<Self> {
        let mut writer = request.into_writer();
        writer.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nTransfer-Encoding: chunked\r\n\r\n")
            .map_err(|e|e.to_string())?;
        let mut events = Self {
            writer,
            base: base.clone(),
        };
        let mut event = base.clone();
        event["choices"] = json!([{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]);
        events.send(&event)?;
        Ok(events)
    }
    fn chunk(&mut self, text: &str) -> Result<()> {
        write!(self.writer, "{:x}\r\n{}\r\n", text.len(), text)
            .and_then(|_| self.writer.flush())
            .map_err(|e| e.to_string())
    }
    pub fn send(&mut self, event: &Value) -> Result<()> {
        self.chunk(&format!("data: {event}\n\n"))
    }
    pub fn delta(&mut self, delta: &str) -> Result<()> {
        let mut event = self.base.clone();
        event["choices"] = json!([{"index":0,"delta":{"content":delta},"finish_reason":null}]);
        self.send(&event)
    }
    pub fn finish(&mut self) -> Result<()> {
        self.chunk("data: [DONE]\n\n")?;
        self.writer
            .write_all(b"0\r\n\r\n")
            .and_then(|_| self.writer.flush())
            .map_err(|e| e.to_string())
    }
}

pub struct Text {
    raw: Vec<u8>,
    pending: Vec<u8>,
    content: String,
    stops: Vec<Vec<u8>>,
}

impl Text {
    pub fn new(stop: &Value) -> Result<Self> {
        let stops = match stop {
            Value::Null => vec![],
            Value::String(s) => vec![s.as_bytes().to_vec()],
            Value::Array(a) if a.len() <= 16 => a
                .iter()
                .map(|s| {
                    s.as_str()
                        .map(|s| s.as_bytes().to_vec())
                        .ok_or_else(|| "Expected stop strings".to_string())
                })
                .collect::<Result<_>>()?,
            _ => return Err("Expected up to 16 stop strings".into()),
        };
        if stops.iter().any(Vec::is_empty) {
            return Err("Empty stop string".into());
        }
        Ok(Self {
            raw: vec![],
            pending: vec![],
            content: String::new(),
            stops,
        })
    }

    pub fn push(&mut self, piece: &[u8], end: bool, last: bool) -> (String, bool) {
        self.raw.extend_from_slice(piece);
        if !end {
            self.pending.extend_from_slice(piece);
        }
        let matched = self
            .stops
            .iter()
            .filter_map(|s| self.pending.windows(s.len()).position(|part| part == s))
            .min();
        let mut emit = matched.unwrap_or(self.pending.len());
        if !last && !end && matched.is_none() {
            // Retain only the suffix which might still become a stop sequence.
            for stop in &self.stops {
                let max = (stop.len() - 1).min(self.pending.len());
                if let Some(n) = (1..=max)
                    .rev()
                    .find(|&n| self.pending.ends_with(&stop[..n]))
                {
                    emit = emit.min(self.pending.len() - n);
                }
            }
            let mut offset = 0;
            while let Err(e) = std::str::from_utf8(&self.pending[offset..emit]) {
                offset += e.valid_up_to();
                if let Some(n) = e.error_len() {
                    offset += n;
                } else {
                    emit = offset;
                    break;
                }
            }
        }
        let delta = String::from_utf8_lossy(&self.pending[..emit]).into_owned();
        self.pending.drain(..emit);
        self.content.push_str(&delta);
        (delta, matched.is_some())
    }

    pub fn content(&self) -> &str {
        &self.content
    }
    pub fn raw(&self) -> String {
        String::from_utf8_lossy(&self.raw).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_partial_text_or_stop_leaks() {
        let mut text = Text::new(&json!(["end", "ending"])).unwrap();
        assert_eq!(text.push(b"hi \xe2", false, false), ("hi ".into(), false));
        assert_eq!(
            text.push(b"\x82\xac en", false, false),
            ("€ ".into(), false)
        );
        assert_eq!(text.push(b"ding rest", false, false), ("".into(), true));
        assert_eq!(text.content(), "hi € ");
        assert_eq!(text.raw(), "hi € ending rest");
    }
    #[test]
    fn flush_pending_at_end_without_eog_piece() {
        let mut text = Text::new(&json!("stop")).unwrap();
        assert_eq!(text.push(b"st", false, false).0, "");
        assert_eq!(text.push(b"<eos>", true, false).0, "st");
        assert_eq!(text.content(), "st");
        assert_eq!(text.raw(), "st<eos>");
        assert!(Text::new(&json!([""])).is_err());
    }
}
