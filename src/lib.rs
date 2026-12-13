mod decode;
mod encode;
mod expressions;
mod infer;
mod parse;
mod record;
mod sexp;
mod temporal;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_polars::PolarsAllocator;

use crate::decode::{DtypeSpec, TAG_FIELD};

fn names_a_dtype_this_plugin_lacks(error: &serde_json::Error) -> bool {
    error.to_string().starts_with("unknown variant")
}

#[pyfunction]
fn parse_dtype_spec(spec: &str) -> PyResult<()> {
    match serde_json::from_str::<DtypeSpec>(spec) {
        Ok(_) => Ok(()),
        Err(e) if names_a_dtype_this_plugin_lacks(&e) => Err(PyTypeError::new_err(format!(
            "decode() does not support this dtype: {e}"
        ))),
        Err(e) => Err(PyValueError::new_err(e.to_string())),
    }
}

#[pymodule]
fn _internal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("TAG_FIELD", TAG_FIELD)?;
    m.add_function(wrap_pyfunction!(parse_dtype_spec, m)?)?;
    Ok(())
}

#[global_allocator]
static ALLOC: PolarsAllocator = PolarsAllocator::new();
