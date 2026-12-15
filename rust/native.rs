//! The only unsafe code in the worker. Native-owned spans are copied before
//! the next call and no two threads can borrow a Session concurrently.
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, NonNull};
use std::slice;

use crate::{Config, Result};

type Handle = *mut c_void;
extern "C" {
    fn lf_error() -> *const c_char;
    fn lf_open(
        path: *const c_char,
        config: *const c_char,
        width: *mut i32,
        vocab: *mut i32,
    ) -> Handle;
    fn lf_close(s: Handle);
    fn lf_prompt(
        s: Handle,
        body: *const c_char,
        prompt: *mut *const u8,
        length: *mut usize,
    ) -> bool;
    fn lf_tokens(
        s: Handle,
        text: *const u8,
        length: i32,
        add: bool,
        special: bool,
        tokens: *mut *const i32,
        count: *mut usize,
    ) -> bool;
    fn lf_begin(s: Handle, body: *const c_char, ids: *const i32, n: usize) -> bool;
    fn lf_decode(
        s: Handle,
        pass: u32,
        position: i32,
        n: i32,
        tokens: *const i32,
        embeddings: *const f32,
        hidden: *mut f32,
        all: bool,
    ) -> bool;
    fn lf_logits(s: Handle, output: *mut f32) -> bool;
    fn lf_sample(s: Handle, token: *mut i32, end: *mut bool) -> bool;
    fn lf_piece(s: Handle, id: i32, piece: *mut *const u8, length: *mut usize) -> bool;
}

fn error() -> String {
    // SAFETY: the bridge maintains a NUL-terminated thread-local error buffer.
    unsafe { CStr::from_ptr(lf_error()) }
        .to_string_lossy()
        .into_owned()
}

fn check(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(error())
    }
}

pub struct Session {
    raw: NonNull<c_void>,
    width: usize,
    vocab: usize,
    batch: usize,
    context: usize,
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: lf_open transfers exclusive ownership and we are not Clone.
        unsafe { lf_close(self.raw.as_ptr()) }
    }
}

pub enum Input<'a> {
    Tokens(&'a [i32]),
    Hidden(&'a [f32]),
}

impl Session {
    pub fn open(config: &Config) -> Result<Self> {
        let path = CString::new(config.path.as_bytes()).map_err(|_| "Invalid model path")?;
        let options = CString::new(config.settings().to_string()).map_err(|_| "Invalid options")?;
        let (mut width, mut vocab) = (0, 0);
        // SAFETY: paths remain alive through the call, dimensions are validated by the bridge.
        let raw = NonNull::new(unsafe {
            lf_open(path.as_ptr(), options.as_ptr(), &mut width, &mut vocab)
        })
        .ok_or_else(error)?;
        Ok(Self {
            raw,
            width: width as usize,
            vocab: vocab as usize,
            batch: config.batch,
            context: config.context,
        })
    }

    pub fn prompt(&mut self, body: &CStr) -> Result<String> {
        let (mut data, mut len) = (null(), 0);
        // SAFETY: on success data refers to len bytes in the session's prompt string.
        unsafe {
            check(lf_prompt(
                self.raw.as_ptr(),
                body.as_ptr(),
                &mut data,
                &mut len,
            ))?;
            if len == 0 || len > 16 * 1024 * 1024 {
                return Err("Empty or oversized rendered prompt".into());
            }
            String::from_utf8(slice::from_raw_parts(data, len).to_owned())
                .map_err(|_| "Invalid UTF-8 template".into())
        }
    }

    pub fn tokenize(&mut self, text: &str, add: bool, special: bool) -> Result<Vec<i32>> {
        let (mut data, mut len) = (null(), 0);
        let n = i32::try_from(text.len()).map_err(|_| "Text too long")?;
        // SAFETY: byte count matches the borrowed string, empty vectors may have null data.
        unsafe {
            check(lf_tokens(
                self.raw.as_ptr(),
                text.as_ptr(),
                n,
                add,
                special,
                &mut data,
                &mut len,
            ))?;
            if len == 0 {
                return Ok(vec![]);
            }
            Ok(slice::from_raw_parts(data, len).to_owned())
        }
    }

    pub fn begin(&mut self, body: &CStr, tokens: &[i32]) -> Result<()> {
        self.validate_tokens(tokens)?;
        // SAFETY: no request pointer is retained by the bridge.
        check(unsafe {
            lf_begin(
                self.raw.as_ptr(),
                body.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
            )
        })
    }

    fn validate_tokens(&self, tokens: &[i32]) -> Result<()> {
        if tokens.is_empty() || tokens.iter().any(|&id| id as usize >= self.vocab) {
            return Err("Empty prompt or token outside vocabulary".into());
        }
        Ok(())
    }

    pub fn decode(
        &mut self,
        pass: u32,
        position: usize,
        input: Input<'_>,
        all: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        let (ids, embeddings, rows) = match input {
            Input::Tokens(ids) => {
                self.validate_tokens(ids)?;
                (ids.as_ptr(), null(), ids.len())
            }
            Input::Hidden(x) if x.len() % self.width == 0 => {
                (null(), x.as_ptr(), x.len() / self.width)
            }
            _ => return Err("Embedding shape mismatch".into()),
        };
        if rows == 0 || rows > self.batch || position.saturating_add(rows) > self.context {
            return Err("Batch exceeds context or worker limit".into());
        }
        output.resize(if all { rows } else { 1 } * self.width, 0.0);
        // SAFETY: each input covers rows tokens or rows * width floats. output
        // has exactly the capacity required by lf_decode and cannot alias input.
        check(unsafe {
            lf_decode(
                self.raw.as_ptr(),
                pass,
                position as i32,
                rows as i32,
                ids,
                embeddings,
                output.as_mut_ptr(),
                all,
            )
        })?;
        if output.iter().any(|x| !x.is_finite()) {
            return Err("Nonfinite recurrent hidden state".into());
        }
        Ok(())
    }

    pub fn logits(&mut self) -> Result<Vec<f32>> {
        let mut result = vec![0.0; self.vocab];
        // SAFETY: lf_logits copies exactly n_vocab floats.
        check(unsafe { lf_logits(self.raw.as_ptr(), result.as_mut_ptr()) })?;
        Ok(result)
    }

    pub fn sample(&mut self) -> Result<(i32, bool)> {
        let (mut id, mut end) = (0, false);
        // SAFETY: output parameters have matching ABI types.
        check(unsafe { lf_sample(self.raw.as_ptr(), &mut id, &mut end) })?;
        Ok((id, end))
    }

    pub fn piece(&mut self, token: i32) -> Result<Vec<u8>> {
        let (mut data, mut len) = (null(), 0);
        // SAFETY: the bridge validates the id and returns a borrowed byte span.
        unsafe {
            check(lf_piece(self.raw.as_ptr(), token, &mut data, &mut len))?;
            if len == 0 {
                return Ok(vec![]);
            }
            Ok(slice::from_raw_parts(data, len).to_owned())
        }
    }
}
