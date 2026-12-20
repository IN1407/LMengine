//! Per-session decoding. MLX supplies logits and sampling. Rust owns chunking,
//! target verification, limits, cancellation boundaries and rollback decisions.
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::HashMap;

const MATCH: usize = 8;
const MAX: usize = 8;
const MIN: usize = 2;

#[derive(Default)]
struct Predictor {
    history: Vec<u32>,
    positions: HashMap<[u32; MATCH], usize>,
}

impl Predictor {
    // Insert a key only when at least one continuation token is known.
    fn push(&mut self, token: u32) {
        let len = self.history.len();
        if len >= MATCH {
            let key = self.history[len - MATCH..].try_into().unwrap();
            self.positions.insert(key, len);
        }
        self.history.push(token);
    }
    fn predict(&self, budget: usize) -> Vec<u32> {
        let n = self.history.len();
        if n < MATCH || budget < MIN {
            return vec![];
        }
        let Some(&offset) = self.positions.get(&self.history[n - MATCH..]) else {
            return vec![];
        };
        // Repeated patterns can overlap the current suffix.
        let period = &self.history[offset..];
        period
            .iter()
            .copied()
            .cycle()
            .take(budget.min(MAX))
            .collect()
    }
}

#[pyclass]
pub struct Decoder {
    prompt: Vec<u32>,
    chunk: usize,
    eos: Vec<u32>,
    remaining: usize,
    previous: Option<u32>,
    predictor: Option<Predictor>,
    #[pyo3(get)]
    drafted: usize,
    #[pyo3(get)]
    accepted: usize,
}

#[pymethods]
impl Decoder {
    #[new]
    fn new(
        ids: Vec<u32>,
        ctx: usize,
        limit: usize,
        chunk: usize,
        repeat: bool,
        eos: Vec<u32>,
    ) -> PyResult<Self> {
        if ids.is_empty()
            || limit == 0
            || ctx > 1_048_576
            || limit > ctx.saturating_sub(ids.len())
            || !(1..=4096).contains(&chunk)
        {
            return Err(PyValueError::new_err(
                "Invalid chunk size or prompt plus completion exceeds context",
            ));
        }
        let predictor = repeat.then(|| {
            let mut p = Predictor::default();
            for &id in &ids {
                p.push(id)
            }
            p
        });
        Ok(Self {
            prompt: ids,
            chunk,
            eos,
            remaining: limit,
            previous: None,
            predictor,
            drafted: 0,
            accepted: 0,
        })
    }

    fn step(&mut self, session: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
        if self.remaining == 0 {
            return Ok(vec![]);
        }
        let mut proposal = vec![];
        let logits = if let Some(last) = self.previous {
            if let Some(p) = self.predictor.as_ref() {
                proposal = p.predict(self.remaining - 1);
            }
            if !proposal.is_empty() {
                session.call_method0("checkpoint")?;
                self.drafted += proposal.len();
            }
            let mut batch = vec![last];
            batch.extend_from_slice(&proposal);
            session.call_method1("forward", (batch, !proposal.is_empty()))?
        } else {
            let final_start = ((self.prompt.len() - 1) / self.chunk) * self.chunk;
            for ids in self.prompt[..final_start].chunks(self.chunk) {
                session.call_method1("consume", (ids.to_vec(),))?;
            }
            let result =
                session.call_method1("forward", (self.prompt[final_start..].to_vec(), false))?;
            self.prompt = Vec::new();
            result
        };
        let mut output = Vec::with_capacity(proposal.len() + 1);
        for i in 0..=proposal.len() {
            // Sample only visited positions. Rejected proposals never advance
            // the random key, penalty history or EOS counters.
            let token: u32 = session.call_method1("sample", (&logits, i))?.extract()?;
            output.push(token);
            self.remaining -= 1;
            if self.eos.contains(&token) {
                self.remaining = 0;
            }
            if let Some(pred) = self.predictor.as_mut() {
                pred.push(token)
            }
            if i == proposal.len() {
                break;
            }
            if proposal[i] != token {
                if self.remaining > 0 {
                    let mut valid = vec![self.previous.unwrap()];
                    valid.extend_from_slice(&proposal[..i]);
                    session.call_method1("restore", (valid,))?;
                }
                break;
            }
            self.accepted += 1;
            if self.remaining == 0 {
                break;
            }
        }
        if !proposal.is_empty() {
            session.call_method0("commit")?;
        }
        self.previous = output.last().copied();
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn suffix_prediction_is_bounded_and_private() {
        let mut p = Predictor::default();
        for x in 0..8 {
            p.push(x)
        }
        assert!(p.predict(100).is_empty());
        for x in [12, 13, 14, 0, 1, 2, 3, 4, 5, 6, 7] {
            p.push(x)
        }
        assert_eq!(p.predict(3), [12, 13, 14]);
        assert!(p.predict(1).is_empty());
        assert!(Predictor::default().predict(9).is_empty());
        let mut looped = Predictor::default();
        for _ in 0..10 {
            looped.push(8)
        }
        assert_eq!(looped.predict(12), [8; 8]);
    }
}
