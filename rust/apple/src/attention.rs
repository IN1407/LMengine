//! Rust-side validation and dispatch for packed Qwen4 attention.
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};

type Shape = (usize, usize, usize, usize);

fn shape(a: &Bound<'_, PyAny>) -> PyResult<Shape> {
    a.getattr("shape")?.extract()
}

#[pyclass]
pub struct PackedAttention {
    mx: Py<PyAny>,
    kernel: Py<PyAny>,
    #[pyo3(get)]
    sparse_rows: usize,
    #[pyo3(get)]
    dense_rows: usize,
}

#[pymethods]
impl PackedAttention {
    #[new]
    fn new(py: Python<'_>) -> PyResult<Self> {
        let mx = py.import("mlx.core")?;
        if !mx
            .getattr("metal")?
            .call_method0("is_available")?
            .is_truthy()?
        {
            return Err(PyValueError::new_err("Metal is unavailable"));
        }
        let kernel = mx.getattr("fast")?.call_method1(
            "metal_kernel",
            (
                "lmengine_packed_qsa",
                vec![
                    "q", "kw", "ks", "kb", "vw", "vs", "vb", "picks", "info", "factor",
                ],
                vec!["out"],
                include_str!("packed.metal"),
            ),
        )?;
        Ok(Self {
            mx: mx.into_any().unbind(),
            kernel: kernel.unbind(),
            sparse_rows: 0,
            dense_rows: 0,
        })
    }

    // Never hand Metal a strided slice of a partially filled history. Pass
    // the backing allocation, the actual length and the physical pitch.
    #[allow(clippy::too_many_arguments)]
    fn attend<'py>(
        &mut self,
        py: Python<'py>,
        q: &Bound<'py, PyAny>,
        cache: &Bound<'py, PyAny>,
        picks: &Bound<'py, PyAny>,
        ratio: usize,
        scale: f32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mx = self.mx.bind(py);
        let (batch, heads, steps, width) = shape(q)?;
        let dtype = q.getattr("dtype")?;
        let bits: usize = cache.getattr("bits")?.extract()?;
        let group: usize = cache.getattr("group_size")?.extract()?;
        let len: usize = cache.getattr("offset")?.extract()?;
        let k = cache.getattr("keys")?;
        let v = cache.getattr("values")?;
        let (_, kv, cap, _) = shape(&k.get_item(0)?)?;
        if batch != 1
            || !(1..=4096).contains(&heads)
            || kv == 0
            || heads % kv != 0
            || !matches!(width, 64 | 128 | 192 | 256)
            || !matches!(bits, 4 | 8)
            || group != 64
            || !(1..=4096).contains(&steps)
            || steps > len
            || len > cap
            || cap > 1_048_576
            || !(1..=256).contains(&ratio)
            || !scale.is_finite()
            || scale <= 0.
            || !(dtype.eq(mx.getattr("float16")?)?
                || dtype.eq(mx.getattr("bfloat16")?)?
                || dtype.eq(mx.getattr("float32")?)?)
        {
            return Err(PyValueError::new_err(
                "Invalid attention geometry, quantization or scale",
            ));
        }
        let inputs = PyList::empty(py);
        inputs.append(q)?;
        for cache in [k, v] {
            for i in 0..3 {
                let a = cache.get_item(i)?;
                let (d, t) = if i == 0 {
                    (width * bits / 32, mx.getattr("uint32")?)
                } else {
                    (width / group, dtype.clone())
                };
                if shape(&a)? != (1, kv, cap, d) || !a.getattr("dtype")?.eq(t)? {
                    return Err(PyValueError::new_err("Malformed packed KV buffer"));
                }
                inputs.append(a)?;
            }
        }
        let selected = !picks.is_none();
        let count = if selected {
            let (b, n, c): (usize, usize, usize) = picks.getattr("shape")?.extract()?;
            if (b, n) != (1, steps)
                || !(1..=65536).contains(&c)
                || !picks.getattr("dtype")?.eq(mx.getattr("int32")?)?
            {
                return Err(PyValueError::new_err(
                    "Expected one int32 block map per query",
                ));
            }
            inputs.append(picks)?;
            c
        } else {
            inputs.append(mx.call_method1("array", (vec![0], mx.getattr("int32")?))?)?;
            1
        };
        inputs.append(mx.call_method1("array", (vec![len, steps, cap], mx.getattr("uint32")?))?)?;
        inputs.append(mx.call_method1("array", (vec![scale], mx.getattr("float32")?))?)?;
        let args = PyDict::new(py);
        args.set_item("inputs", inputs)?;
        let template = PyList::new(
            py,
            [
                ("BITS", bits),
                ("WIDTH", width),
                ("RATIO", ratio),
                ("PICKS", count),
                ("REPEATS", heads / kv),
                ("SPARSE", usize::from(selected)),
            ],
        )?;
        template.append(("T", &dtype))?;
        args.set_item("template", template)?;
        args.set_item("grid", (256, steps, heads))?;
        args.set_item("threadgroup", (256, 1, 1))?;
        args.set_item("output_shapes", vec![(1, heads, steps, width)])?;
        args.set_item("output_dtypes", vec![dtype])?;
        let out = self.kernel.bind(py).call((), Some(&args))?.get_item(0)?;
        let sparse = if selected {
            len.saturating_sub((count + 1) * ratio - 1).min(steps)
        } else {
            0
        };
        self.sparse_rows += sparse;
        self.dense_rows += steps - sparse;
        Ok(out)
    }
}
