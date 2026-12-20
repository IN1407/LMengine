//! Bounded per-layer expert slots. Each slot covers all three projections.
//! Pin an entire run's routes before choosing victims so that a miss cannot
//! evict a hit from the same dispatch.
use pyo3::{exceptions::PyValueError, prelude::*};

#[derive(Clone)]
struct Slots {
    owner: Vec<Option<usize>>,
    index: Vec<Option<usize>>,
    used: Vec<u64>,
    clock: u64,
}

#[derive(Debug)]
struct Transfer {
    local: Vec<usize>,
    fetch: Vec<usize>,
    dest: Vec<usize>,
}

impl Slots {
    fn new(experts: usize, capacity: usize) -> Self {
        Self {
            owner: vec![None; capacity],
            index: vec![None; experts],
            used: vec![0; capacity],
            clock: 0,
        }
    }

    fn next(&mut self, ids: &[usize], k: usize) -> Result<Transfer, &'static str> {
        if ids.is_empty()
            || k == 0
            || k > self.owner.len()
            || ids.len() % k != 0
            || ids.iter().any(|&i| i >= self.index.len())
        {
            return Err("Invalid routed expert ids or insufficient slots for a token");
        }
        let mut required = vec![false; self.index.len()];
        let mut unique = Vec::new();
        let mut n = 0;
        for token in ids.chunks_exact(k) {
            let before = unique.len();
            for &id in token {
                if !required[id] {
                    required[id] = true;
                    unique.push(id);
                }
            }
            if unique.len() > self.owner.len() {
                for &id in &unique[before..] {
                    required[id] = false;
                }
                unique.truncate(before);
                break;
            }
            n += k;
        }
        self.clock += 1;
        let mut fetch = Vec::new();
        let mut dest = Vec::new();
        for id in unique {
            let slot = if let Some(s) = self.index[id] {
                s
            } else {
                let s = (0..self.owner.len())
                    .filter(|&s| !self.owner[s].is_some_and(|i| required[i]))
                    .min_by_key(|&s| self.used[s])
                    .ok_or("No unpinned expert slot")?;
                if let Some(old) = self.owner[s].replace(id) {
                    self.index[old] = None
                }
                self.index[id] = Some(s);
                fetch.push(id);
                dest.push(s);
                s
            };
            self.used[slot] = self.clock;
        }
        let local = ids[..n].iter().map(|&id| self.index[id].unwrap()).collect();
        Ok(Transfer { local, fetch, dest })
    }
}

#[pyclass]
pub struct ExpertPool {
    slots: Slots,
    #[pyo3(get)]
    capacity: usize,
    #[pyo3(get)]
    reads: usize,
}

#[pymethods]
impl ExpertPool {
    #[new]
    fn new(experts: usize, k: usize, row_bytes: usize, budget: usize) -> PyResult<Self> {
        let capacity = budget.checked_div(row_bytes).unwrap_or(0).min(experts);
        if experts > 65536 || k == 0 || capacity < k {
            return Err(PyValueError::new_err(
                "Expert budget too small for one token per layer",
            ));
        }
        Ok(Self {
            slots: Slots::new(experts, capacity),
            capacity,
            reads: 0,
        })
    }
    fn run<'py>(
        &mut self,
        py: Python<'py>,
        routes: Vec<usize>,
        k: usize,
        apply: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let mut outputs = vec![];
        let mut offset = 0;
        while offset < routes.len() {
            let t = self
                .slots
                .next(&routes[offset..], k)
                .map_err(PyValueError::new_err)?;
            let length = t.local.len();
            let start = offset / k;
            self.reads += t.fetch.len();
            // A failed page-in may leave the three projections inconsistent.
            // Invalidate the entire map before accepting another request.
            match apply.call1((start, t.local, t.fetch, t.dest)) {
                Ok(output) => outputs.push(output.unbind()),
                Err(err) => {
                    self.slots = Slots::new(self.slots.index.len(), self.capacity);
                    return Err(err);
                }
            }
            offset += length;
            py.check_signals()?;
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_routes_during_eviction_and_splits_only_between_tokens() {
        let mut slots = Slots::new(5, 3);
        let t = slots.next(&[0, 1, 1, 2, 3, 0], 2).unwrap();
        assert_eq!(t.fetch, [0, 1, 2]);
        assert_eq!(t.local, [0, 1, 1, 2]);
        let t = slots.next(&[3, 0], 2).unwrap();
        assert_eq!(t.fetch, [3]);
        assert_ne!(t.dest[0], 0);
        assert_eq!(t.local[1], 0);
        assert!(slots.next(&[0, 3], 2).unwrap().fetch.is_empty());
        assert!(slots.next(&[5, 1], 2).is_err());
    }
}
