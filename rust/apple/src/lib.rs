//! Opt-in Apple workers. The host project is a read-only dependency.
mod attention;
mod decode;
mod experts;
mod plan;

use pyo3::prelude::*;

#[pymodule]
fn lmengine_apple(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plan::profile, m)?)?;
    m.add_class::<decode::Decoder>()?;
    m.add_class::<attention::PackedAttention>()?;
    m.add_class::<experts::ExpertPool>()?;
    Ok(())
}
