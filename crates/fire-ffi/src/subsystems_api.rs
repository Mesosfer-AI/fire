//! C-ABI FFI bindings for Wave 8 probability distributions (`fire-distributions`),
//! sparse (`COO`/`CSR`) & jagged `NestedTensor` (`fire-sparse`), and profiler,
//! dynamic-shape `ExportedProgram`, and binary ONNX exporter (`fire-export`).

use std::os::raw::c_char;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use fire_compile::SymDim;
use fire_distributions::{
    gumbel_softmax, gumbel_softmax_with_noise, kl_divergence, AnyDistribution, Bernoulli, Beta,
    Categorical, Dirichlet, Distribution, Exponential, Gamma, Gumbel, Laplace, MultivariateNormal,
    Normal, Uniform,
};
use fire_export::{
    export_onnx_bytes, export_onnx_file, export_program, inspect_onnx_bytes, DimConstraint,
    ExportedProgram, ProfileEvent, ProfileSession, ProfilerConfig, TensorSpec,
};
use fire_sparse::{
    nested_scaled_dot_product_attention, sparse_addmm, sparse_mm_csr, NestedTensor,
    SparseCooTensor, SparseCsrTensor,
};
use fire_types::{DType, Device, FireError, FireResult, Generator, Shape};
use serde_json::{json, Value};

use crate::handles::{
    catch_cstring, catch_handle, catch_i64, catch_status, decode_device, decode_dtype, get_tensor,
    insert_blob, insert_distribution, insert_exported_program, insert_nested_tensor,
    insert_profiler_session, insert_sparse_coo, insert_sparse_csr, insert_tensor, read_cstr,
    read_slice, remove_blob, remove_distribution, remove_exported_program, remove_nested_tensor,
    remove_profiler_session, remove_sparse_coo, remove_sparse_csr, remove_tensor, take_graph,
    with_blob, with_distribution, with_exported_program, with_generator_mut, with_nested_tensor,
    with_profiler_session, with_profiler_session_mut, with_sparse_coo, with_sparse_csr,
    write_slice,
};

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

static DEFAULT_DIST_GENERATOR: OnceLock<Mutex<Generator>> = OnceLock::new();

fn with_gen_or_default<F, R>(gen_handle: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Generator) -> FireResult<R>,
{
    if gen_handle == 0 {
        let mut g = DEFAULT_DIST_GENERATOR
            .get_or_init(|| Mutex::new(Generator::new(0)))
            .lock()
            .map_err(|_| {
                FireError::BackendError("Poisoned default distribution generator lock".into())
            })?;
        f(&mut g)
    } else {
        with_generator_mut(gen_handle, f)
    }
}

fn parse_usize_field(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    ctx: &str,
) -> FireResult<usize> {
    let raw = obj.get(key).and_then(Value::as_u64).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{ctx}: missing or invalid non-negative integer '{key}'"
        ))
    })?;
    usize::try_from(raw).map_err(|_| {
        FireError::InvalidArgument(format!("{ctx}: '{key}' value {raw} overflows usize"))
    })
}

fn parse_specs_json(raw: &str) -> FireResult<Vec<TensorSpec>> {
    let parsed: Value = serde_json::from_str(raw).map_err(|e| {
        FireError::InvalidArgument(format!("fire_export_program: invalid specs_json: {e}"))
    })?;
    let arr = parsed.as_array().ok_or_else(|| {
        FireError::InvalidArgument("fire_export_program: specs_json must be a JSON array".into())
    })?;
    let mut specs = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let ctx = format!("fire_export_program: specs_json[{idx}]");
        let obj = item
            .as_object()
            .ok_or_else(|| FireError::InvalidArgument(format!("{ctx} must be a JSON object")))?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| FireError::InvalidArgument(format!("{ctx}: missing string 'name'")))?
            .to_string();
        let dtype_val = obj
            .get("dtype")
            .ok_or_else(|| FireError::InvalidArgument(format!("{ctx}: missing 'dtype'")))?;
        let dtype = if let Some(s) = dtype_val.as_str() {
            DType::parse(s)?
        } else if let Some(code) = dtype_val.as_i64() {
            let code_i32 = i32::try_from(code).map_err(|_| {
                FireError::DTypeMismatch(format!("{ctx}: dtype code {code} out of i32 range"))
            })?;
            decode_dtype(code_i32)?
        } else {
            return Err(FireError::InvalidArgument(format!(
                "{ctx}: 'dtype' must be a dtype string or integer code"
            )));
        };
        let shape_arr = obj
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| FireError::InvalidArgument(format!("{ctx}: missing array 'shape'")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for (axis, dim_val) in shape_arr.iter().enumerate() {
            if let Some(n) = dim_val.as_u64() {
                let d = usize::try_from(n).map_err(|_| {
                    FireError::InvalidArgument(format!(
                        "{ctx}.shape[{axis}]: static dim {n} overflows usize"
                    ))
                })?;
                shape.push(SymDim::Static(d));
            } else if let Some(sym) = dim_val.as_str() {
                shape.push(SymDim::Symbolic(sym.to_string()));
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "{ctx}.shape[{axis}]: expected non-negative integer or symbolic string"
                )));
            }
        }
        specs.push(TensorSpec { name, shape, dtype });
    }
    Ok(specs)
}

fn parse_constraints_json(raw: &str) -> FireResult<Vec<DimConstraint>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let parsed: Value = serde_json::from_str(trimmed).map_err(|e| {
        FireError::InvalidArgument(format!(
            "fire_export_program: invalid constraints_json: {e}"
        ))
    })?;
    let arr = parsed.as_array().ok_or_else(|| {
        FireError::InvalidArgument(
            "fire_export_program: constraints_json must be a JSON array".into(),
        )
    })?;
    let mut constraints = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let ctx = format!("fire_export_program: constraints_json[{idx}]");
        let obj = item
            .as_object()
            .ok_or_else(|| FireError::InvalidArgument(format!("{ctx} must be a JSON object")))?;
        let input_index = parse_usize_field(obj, "input_index", &ctx)?;
        let dim = parse_usize_field(obj, "dim", &ctx)?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| FireError::InvalidArgument(format!("{ctx}: missing string 'name'")))?
            .to_string();
        let min = parse_usize_field(obj, "min", &ctx)?;
        let max = parse_usize_field(obj, "max", &ctx)?;
        constraints.push(DimConstraint {
            input_index,
            dim,
            name,
            min,
            max,
        });
    }
    Ok(constraints)
}

// ---------------------------------------------------------------------------
// Probability Distributions (Group 11)
// ---------------------------------------------------------------------------

/// Creates an opaque `AnyDistribution` handle (`dist_code`: `0=Normal, 1=Uniform, 2=Exponential,
/// 3=Laplace, 4=Gumbel, 5=Gamma, 6=Beta, 7=Categorical(flag 0=probs,1=logits),
/// 8=Bernoulli(flag 0=probs,1=logits), 9=Dirichlet, 10=MultivariateNormal(flag 0=cov,1=scale_tril)`).
#[no_mangle]
pub extern "C" fn fire_dist_new(dist_code: i32, p0: u64, p1: u64, flag: i32) -> u64 {
    catch_handle(|| {
        let dist: AnyDistribution = match dist_code {
            0 => Normal::new(get_tensor(p0)?, get_tensor(p1)?)?.into(),
            1 => Uniform::new(get_tensor(p0)?, get_tensor(p1)?)?.into(),
            2 => Exponential::new(get_tensor(p0)?)?.into(),
            3 => Laplace::new(get_tensor(p0)?, get_tensor(p1)?)?.into(),
            4 => Gumbel::new(get_tensor(p0)?, get_tensor(p1)?)?.into(),
            5 => Gamma::new(get_tensor(p0)?, get_tensor(p1)?)?.into(),
            6 => Beta::new(get_tensor(p0)?, get_tensor(p1)?)?.into(),
            7 => {
                let t = get_tensor(p0)?;
                match flag {
                    0 => Categorical::from_probs(t)?.into(),
                    1 => Categorical::from_logits(t)?.into(),
                    _ => {
                        return Err(FireError::InvalidArgument(format!(
                            "Invalid Categorical flag {flag} (expected 0=probs, 1=logits)"
                        )));
                    }
                }
            }
            8 => {
                let t = get_tensor(p0)?;
                match flag {
                    0 => Bernoulli::from_probs(t)?.into(),
                    1 => Bernoulli::from_logits(t)?.into(),
                    _ => {
                        return Err(FireError::InvalidArgument(format!(
                            "Invalid Bernoulli flag {flag} (expected 0=probs, 1=logits)"
                        )));
                    }
                }
            }
            9 => Dirichlet::new(get_tensor(p0)?)?.into(),
            10 => {
                let loc = get_tensor(p0)?;
                let mat = get_tensor(p1)?;
                match flag {
                    0 => MultivariateNormal::from_covariance_matrix(loc, mat)?.into(),
                    1 => MultivariateNormal::from_scale_tril(loc, mat)?.into(),
                    _ => {
                        return Err(FireError::InvalidArgument(format!(
                            "Invalid MultivariateNormal flag {flag} (expected 0=cov, 1=scale_tril)"
                        )));
                    }
                }
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown distribution dist_code {dist_code} (expected 0..=10)"
                )));
            }
        };
        insert_distribution(dist)
    })
}

/// Returns the analytical mean tensor handle of distribution `d`.
#[no_mangle]
pub extern "C" fn fire_dist_mean(d: u64) -> u64 {
    catch_handle(|| {
        let dist = with_distribution(d, |x| Ok(x.clone()))?;
        insert_tensor(dist.mean()?)
    })
}

/// Returns the analytical variance tensor handle of distribution `d`.
#[no_mangle]
pub extern "C" fn fire_dist_variance(d: u64) -> u64 {
    catch_handle(|| {
        let dist = with_distribution(d, |x| Ok(x.clone()))?;
        insert_tensor(dist.variance()?)
    })
}

/// Returns the differential/Shannon entropy tensor handle of distribution `d`.
#[no_mangle]
pub extern "C" fn fire_dist_entropy(d: u64) -> u64 {
    catch_handle(|| {
        let dist = with_distribution(d, |x| Ok(x.clone()))?;
        insert_tensor(dist.entropy()?)
    })
}

/// Evaluates `log_prob(value)` on distribution `d`.
#[no_mangle]
pub extern "C" fn fire_dist_log_prob(d: u64, value: u64) -> u64 {
    catch_handle(|| {
        let dist = with_distribution(d, |x| Ok(x.clone()))?;
        let val = get_tensor(value)?;
        insert_tensor(dist.log_prob(&val)?)
    })
}

/// Evaluates `cdf(value)` on distribution `d` (supported by `Normal`, `Uniform`, `Exponential`, `Laplace`, `Gumbel`).
#[no_mangle]
pub extern "C" fn fire_dist_cdf(d: u64, value: u64) -> u64 {
    catch_handle(|| {
        let dist = with_distribution(d, |x| Ok(x.clone()))?;
        let val = get_tensor(value)?;
        let out = match &dist {
            AnyDistribution::Normal(x) => x.cdf(&val)?,
            AnyDistribution::Uniform(x) => x.cdf(&val)?,
            AnyDistribution::Exponential(x) => x.cdf(&val)?,
            AnyDistribution::Laplace(x) => x.cdf(&val)?,
            AnyDistribution::Gumbel(x) => x.cdf(&val)?,
            other => {
                return Err(FireError::InvalidArgument(format!(
                    "cdf is not supported for distribution {}",
                    other.type_name()
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Evaluates `icdf(value)` on distribution `d` (supported by `Normal`, `Uniform`, `Exponential`, `Laplace`, `Gumbel`).
#[no_mangle]
pub extern "C" fn fire_dist_icdf(d: u64, value: u64) -> u64 {
    catch_handle(|| {
        let dist = with_distribution(d, |x| Ok(x.clone()))?;
        let val = get_tensor(value)?;
        let out = match &dist {
            AnyDistribution::Normal(x) => x.icdf(&val)?,
            AnyDistribution::Uniform(x) => x.icdf(&val)?,
            AnyDistribution::Exponential(x) => x.icdf(&val)?,
            AnyDistribution::Laplace(x) => x.icdf(&val)?,
            AnyDistribution::Gumbel(x) => x.icdf(&val)?,
            other => {
                return Err(FireError::InvalidArgument(format!(
                    "icdf is not supported for distribution {}",
                    other.type_name()
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Draws samples (`rsample == 0`) or reparameterized samples (`rsample != 0`) from distribution `d`.
///
/// # Safety
/// `sample_shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_sample(
    d: u64,
    sample_shape: *const usize,
    rank: usize,
    gen: u64,
    rsample: i32,
) -> u64 {
    catch_handle(|| {
        let shape = unsafe { read_slice(sample_shape, rank, "sample_shape")? };
        let dist = with_distribution(d, |x| Ok(x.clone()))?;
        let out = with_gen_or_default(gen, |rng| {
            if rsample != 0 {
                dist.rsample(shape, rng)
            } else {
                dist.sample(shape, rng)
            }
        })?;
        insert_tensor(out)
    })
}

/// Computes exact analytical `KL(p || q)` between two distribution handles.
#[no_mangle]
pub extern "C" fn fire_dist_kl_divergence(p: u64, q: u64) -> u64 {
    catch_handle(|| {
        let dp = with_distribution(p, |x| Ok(x.clone()))?;
        let dq = with_distribution(q, |x| Ok(x.clone()))?;
        insert_tensor(kl_divergence(&dp, &dq)?)
    })
}

/// Releases an `AnyDistribution` handle.
#[no_mangle]
pub extern "C" fn fire_dist_free(d: u64) -> i32 {
    catch_status(|| remove_distribution(d))
}

/// Computes Gumbel-Softmax (`gumbels != 0` uses caller-supplied Gumbel noise, else samples via `gen`).
#[no_mangle]
pub extern "C" fn fire_gumbel_softmax(
    logits: u64,
    tau: f64,
    hard: i32,
    dim: isize,
    gumbels: u64,
    gen: u64,
) -> u64 {
    catch_handle(|| {
        let tl = get_tensor(logits)?;
        let out = if gumbels != 0 {
            let tg = get_tensor(gumbels)?;
            gumbel_softmax_with_noise(&tl, &tg, tau, hard != 0, dim)?
        } else {
            with_gen_or_default(gen, |rng| gumbel_softmax(&tl, tau, hard != 0, dim, rng))?
        };
        insert_tensor(out)
    })
}

// ---------------------------------------------------------------------------
// Sparse (COO / CSR) & Jagged NestedTensor (Group 13)
// ---------------------------------------------------------------------------

/// Creates a 2D `SparseCooTensor` handle from `(indices, values, shape)`.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_sparse_coo_new(
    indices: u64,
    values: u64,
    shape: *const usize,
    rank: usize,
) -> u64 {
    catch_handle(|| {
        let dims = unsafe { read_slice(shape, rank, "shape")? };
        let sh = Shape::try_new(dims)?;
        let idx = get_tensor(indices)?;
        let val = get_tensor(values)?;
        insert_sparse_coo(SparseCooTensor::new(idx, val, sh)?)
    })
}

/// Coalesces a `SparseCooTensor` handle, returning a new coalesced `SparseCooTensor` handle.
#[no_mangle]
pub extern "C" fn fire_sparse_coo_coalesce(sp: u64) -> u64 {
    catch_handle(|| {
        let coalesced = with_sparse_coo(sp, SparseCooTensor::coalesce)?;
        insert_sparse_coo(coalesced)
    })
}

/// Materializes a `SparseCooTensor` into a dense 2D tensor handle.
#[no_mangle]
pub extern "C" fn fire_sparse_coo_to_dense(sp: u64) -> u64 {
    catch_handle(|| {
        let dense = with_sparse_coo(sp, SparseCooTensor::to_dense)?;
        insert_tensor(dense)
    })
}

/// Converts a `SparseCooTensor` handle into a `SparseCsrTensor` handle.
#[no_mangle]
pub extern "C" fn fire_sparse_coo_to_csr(sp: u64) -> u64 {
    catch_handle(|| {
        let csr = with_sparse_coo(sp, SparseCsrTensor::from_coo)?;
        insert_sparse_csr(csr)
    })
}

/// Returns a cloned tensor handle of the `[2, nnz]` coordinate indices of `SparseCooTensor`.
#[no_mangle]
pub extern "C" fn fire_sparse_coo_indices(sp: u64) -> u64 {
    catch_handle(|| {
        let idx = with_sparse_coo(sp, |s| Ok(s.indices().clone()))?;
        insert_tensor(idx)
    })
}

/// Returns a cloned tensor handle of the `[nnz]` values of `SparseCooTensor`.
#[no_mangle]
pub extern "C" fn fire_sparse_coo_values(sp: u64) -> u64 {
    catch_handle(|| {
        let val = with_sparse_coo(sp, |s| Ok(s.values().clone()))?;
        insert_tensor(val)
    })
}

/// Releases a `SparseCooTensor` handle.
#[no_mangle]
pub extern "C" fn fire_sparse_coo_free(sp: u64) -> i32 {
    catch_status(|| remove_sparse_coo(sp))
}

/// Creates a 2D `SparseCsrTensor` handle from `(crow, col, values, shape)`.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_sparse_csr_new(
    crow: u64,
    col: u64,
    values: u64,
    shape: *const usize,
    rank: usize,
) -> u64 {
    catch_handle(|| {
        let dims = unsafe { read_slice(shape, rank, "shape")? };
        let sh = Shape::try_new(dims)?;
        let tcrow = get_tensor(crow)?;
        let tcol = get_tensor(col)?;
        let tval = get_tensor(values)?;
        insert_sparse_csr(SparseCsrTensor::new(tcrow, tcol, tval, sh)?)
    })
}

/// Materializes a `SparseCsrTensor` into a dense 2D tensor handle.
#[no_mangle]
pub extern "C" fn fire_sparse_csr_to_dense(sp: u64) -> u64 {
    catch_handle(|| {
        let dense = with_sparse_csr(sp, SparseCsrTensor::to_dense)?;
        insert_tensor(dense)
    })
}

/// Converts a `SparseCsrTensor` handle into a `SparseCooTensor` handle.
#[no_mangle]
pub extern "C" fn fire_sparse_csr_to_coo(sp: u64) -> u64 {
    catch_handle(|| {
        let coo = with_sparse_csr(sp, SparseCsrTensor::to_coo)?;
        insert_sparse_coo(coo)
    })
}

/// Computes differentiable sparse-dense matrix multiplication `sp @ dense_b`.
#[no_mangle]
pub extern "C" fn fire_sparse_csr_spmm(sp: u64, dense_b: u64) -> u64 {
    catch_handle(|| {
        let tb = get_tensor(dense_b)?;
        let out = with_sparse_csr(sp, |s| sparse_mm_csr(s, &tb))?;
        insert_tensor(out)
    })
}

/// Computes `beta * input + alpha * (sp @ dense_b)` with full autograd.
#[no_mangle]
pub extern "C" fn fire_sparse_csr_addmm(
    input: u64,
    sp: u64,
    dense_b: u64,
    beta: f64,
    alpha: f64,
) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tb = get_tensor(dense_b)?;
        let out = with_sparse_csr(sp, |s| sparse_addmm(&tin, s, &tb, beta, alpha))?;
        insert_tensor(out)
    })
}

/// Returns a cloned tensor handle for CSR `crow_indices`.
#[no_mangle]
pub extern "C" fn fire_sparse_csr_crow(sp: u64) -> u64 {
    catch_handle(|| {
        let t = with_sparse_csr(sp, |s| Ok(s.crow_indices().clone()))?;
        insert_tensor(t)
    })
}

/// Returns a cloned tensor handle for CSR `col_indices`.
#[no_mangle]
pub extern "C" fn fire_sparse_csr_col(sp: u64) -> u64 {
    catch_handle(|| {
        let t = with_sparse_csr(sp, |s| Ok(s.col_indices().clone()))?;
        insert_tensor(t)
    })
}

/// Returns a cloned tensor handle for CSR `values`.
#[no_mangle]
pub extern "C" fn fire_sparse_csr_values(sp: u64) -> u64 {
    catch_handle(|| {
        let t = with_sparse_csr(sp, |s| Ok(s.values().clone()))?;
        insert_tensor(t)
    })
}

/// Releases a `SparseCsrTensor` handle.
#[no_mangle]
pub extern "C" fn fire_sparse_csr_free(sp: u64) -> i32 {
    catch_status(|| remove_sparse_csr(sp))
}

/// Creates a packed jagged `NestedTensor` handle from `tensors[0..count]`.
///
/// # Safety
/// `tensors` must be valid for reads of `count` handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_nested_new(tensors: *const u64, count: usize) -> u64 {
    catch_handle(|| {
        let ids = unsafe { read_slice(tensors, count, "tensors")? };
        let mut list = Vec::with_capacity(ids.len());
        for &id in ids {
            list.push(get_tensor(id)?);
        }
        insert_nested_tensor(NestedTensor::from_tensors(&list)?)
    })
}

/// Returns the number of ragged sequences stored in a `NestedTensor` handle, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_nested_len(nt: u64) -> i64 {
    catch_i64(|| with_nested_tensor(nt, |t| Ok(t.len() as i64)))
}

/// Unbinds a `NestedTensor` into zero-copy view handles written to `out_handles[0..max_len]`,
/// returning the number of unbound sequences (or `-1` on error).
///
/// # Safety
/// `out_handles` must be valid for writes of `max_len` elements when `max_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_nested_unbind(nt: u64, out_handles: *mut u64, max_len: usize) -> i64 {
    catch_i64(|| {
        let out_slots = unsafe { write_slice(out_handles, max_len, "out_handles")? };
        let parts = with_nested_tensor(nt, NestedTensor::unbind)?;
        if parts.len() > max_len {
            return Err(FireError::InvalidArgument(format!(
                "fire_nested_unbind: max_len ({max_len}) is smaller than nested length ({})",
                parts.len()
            )));
        }
        let mut inserted = Vec::with_capacity(parts.len());
        let write_res: FireResult<()> = (|| {
            for (idx, part) in parts.into_iter().enumerate() {
                let h = insert_tensor(part)?;
                inserted.push(h);
                out_slots[idx] = h;
            }
            Ok(())
        })();
        if let Err(err) = write_res {
            for h in inserted {
                let _ = remove_tensor(h);
            }
            for slot in out_slots.iter_mut() {
                *slot = 0;
            }
            return Err(err);
        }
        Ok(inserted.len() as i64)
    })
}

/// Converts a `NestedTensor` into a dense padded tensor (`max_len < 0` uses natural max length).
#[no_mangle]
pub extern "C" fn fire_nested_to_padded(nt: u64, padding_value: f64, max_len: i64) -> u64 {
    catch_handle(|| {
        let out = with_nested_tensor(nt, |t| {
            if max_len < 0 {
                t.to_padded_tensor(padding_value, None)
            } else {
                let mut sz = Vec::with_capacity(2 + t.tail_shape().rank());
                sz.push(t.len());
                sz.push(max_len as usize);
                sz.extend_from_slice(t.tail_shape().dims());
                t.to_padded_tensor(padding_value, Some(&sz))
            }
        })?;
        insert_tensor(out)
    })
}

/// Packs a dense padded tensor `[B, T, ...]` into a `NestedTensor` using `lengths[0..count]`.
///
/// # Safety
/// `lengths` must be valid for reads of `count` elements when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_nested_from_padded(
    padded: u64,
    lengths: *const usize,
    count: usize,
) -> u64 {
    catch_handle(|| {
        let tp = get_tensor(padded)?;
        let lens = unsafe { read_slice(lengths, count, "lengths")? };
        insert_nested_tensor(NestedTensor::from_padded_tensor(&tp, lens)?)
    })
}

/// Computes padding-free variable-length scaled dot-product attention over `NestedTensor`s `(q, k, v)`.
#[no_mangle]
pub extern "C" fn fire_nested_varlen_sdpa(
    q: u64,
    k: u64,
    v: u64,
    is_causal: i32,
    has_scale: i32,
    scale: f64,
) -> u64 {
    catch_handle(|| {
        let nq = with_nested_tensor(q, |t| Ok(t.clone()))?;
        let nk = with_nested_tensor(k, |t| Ok(t.clone()))?;
        let nv = with_nested_tensor(v, |t| Ok(t.clone()))?;
        let scale_opt = (has_scale != 0).then_some(scale as f32);
        let out =
            nested_scaled_dot_product_attention(&nq, &nk, &nv, is_causal != 0, scale_opt, false)?;
        insert_nested_tensor(out)
    })
}

/// Releases a `NestedTensor` handle.
#[no_mangle]
pub extern "C" fn fire_nested_free(nt: u64) -> i32 {
    catch_status(|| remove_nested_tensor(nt))
}

// ---------------------------------------------------------------------------
// Profiler, ExportedProgram & ONNX Wire Exporter (Group 14)
// ---------------------------------------------------------------------------

/// Starts a new `ProfileSession` handle with CPU and Device activities enabled.
#[no_mangle]
pub extern "C" fn fire_profiler_start() -> u64 {
    catch_handle(|| {
        let cfg = ProfilerConfig::default()
            .with_record_shapes(true)
            .with_profile_memory(true)
            .with_stack(true);
        insert_profiler_session(ProfileSession::start(cfg)?)
    })
}

/// Records a custom scoped timing/memory event into an active `ProfileSession`.
///
/// # Safety
/// `name` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_profiler_record_scope(
    sess: u64,
    name: *const c_char,
    duration_us: u64,
    bytes: usize,
) -> i32 {
    catch_status(|| {
        let scope_name = unsafe { read_cstr(name, "name")? }.to_string();
        let ev = ProfileEvent {
            name: scope_name,
            category: "user_scope".to_string(),
            device: Device::Cpu,
            start_us: 0,
            duration_us,
            thread_id: 1,
            input_shapes: Vec::new(),
            memory_bytes_delta: i64::try_from(bytes).unwrap_or(i64::MAX),
        };
        with_profiler_session(sess, |s| {
            s.record_event(ev);
            Ok(())
        })
    })
}

/// Stops a `ProfileSession` and returns its Chrome Trace Event Format JSON string
/// (must be freed with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_profiler_stop_and_json(sess: u64) -> *mut c_char {
    catch_cstring(|| {
        with_profiler_session_mut(sess, |s| {
            s.stop();
            s.export_chrome_trace_json()
        })
    })
}

/// Returns a JSON summary (`{"rows": [...], "table": "..."}`) of aggregated profiler events
/// (must be freed with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_profiler_summary_json(sess: u64) -> *mut c_char {
    catch_cstring(|| {
        with_profiler_session(sess, |s| {
            let rows: Vec<Value> = s
                .key_averages()
                .into_iter()
                .map(|r| {
                    json!({
                        "name": r.name,
                        "calls": r.calls,
                        "total_us": r.total_us,
                        "avg_us": r.avg_us,
                        "max_us": r.max_us,
                        "memory_bytes_delta": r.memory_bytes_delta,
                    })
                })
                .collect();
            let table = s.format_table();
            Ok(json!({
                "rows": rows,
                "table": table,
            })
            .to_string())
        })
    })
}

/// Releases a `ProfileSession` handle.
#[no_mangle]
pub extern "C" fn fire_profiler_free(sess: u64) -> i32 {
    catch_status(|| remove_profiler_session(sess))
}

/// Consumes a `GraphBuilder` handle and constructs an `ExportedProgram` handle.
///
/// # Safety
/// - `param_names` and `param_handles` must be valid for reads of `num_params` elements when `num_params > 0`.
/// - Each string pointer in `param_names`, plus `specs_json` (and `constraints_json` if non-null),
///   must be valid NUL-terminated UTF-8 C strings.
#[no_mangle]
pub unsafe extern "C" fn fire_export_program(
    graph: u64,
    output_id: usize,
    param_names: *const *const c_char,
    param_handles: *const u64,
    num_params: usize,
    specs_json: *const c_char,
    constraints_json: *const c_char,
) -> u64 {
    catch_handle(|| {
        let name_ptrs = unsafe { read_slice(param_names, num_params, "param_names")? };
        let handle_ids = unsafe { read_slice(param_handles, num_params, "param_handles")? };
        let mut params = Vec::with_capacity(num_params);
        for (&np, &hid) in name_ptrs.iter().zip(handle_ids.iter()) {
            let pname = unsafe { read_cstr(np, "param_names[i]")? }.to_string();
            let pt = get_tensor(hid)?;
            params.push((pname, pt));
        }

        let specs_str = unsafe { read_cstr(specs_json, "specs_json")? };
        let specs = parse_specs_json(specs_str)?;

        let constraints = if constraints_json.is_null() {
            Vec::new()
        } else {
            let c_str = unsafe { read_cstr(constraints_json, "constraints_json")? };
            parse_constraints_json(c_str)?
        };

        let builder = take_graph(graph)?;
        let ir = builder.finish(output_id)?;
        let prog = export_program(ir, params, specs, constraints)?;
        insert_exported_program(prog)
    })
}

/// Executes an `ExportedProgram` on user `inputs[0..num_inputs]`, writing output tensor handles
/// into `out_handles[0..max_outputs]` and returning the output count (or `-1` on error).
///
/// # Safety
/// `inputs` must be valid for `num_inputs` reads; `out_handles` must be valid for `max_outputs` writes.
#[no_mangle]
pub unsafe extern "C" fn fire_exported_program_run(
    prog: u64,
    inputs: *const u64,
    num_inputs: usize,
    out_handles: *mut u64,
    max_outputs: usize,
) -> i64 {
    catch_i64(|| {
        let in_ids = unsafe { read_slice(inputs, num_inputs, "inputs")? };
        let out_slots = unsafe { write_slice(out_handles, max_outputs, "out_handles")? };
        let mut owned = Vec::with_capacity(in_ids.len());
        for &id in in_ids {
            owned.push(get_tensor(id)?);
        }
        let outputs = with_exported_program(prog, |p| p.run(&owned))?;
        if outputs.len() > max_outputs {
            return Err(FireError::InvalidArgument(format!(
                "fire_exported_program_run: max_outputs ({max_outputs}) is smaller than output count ({})",
                outputs.len()
            )));
        }
        let mut inserted = Vec::with_capacity(outputs.len());
        let write_res: FireResult<()> = (|| {
            for (idx, out) in outputs.into_iter().enumerate() {
                let h = insert_tensor(out)?;
                inserted.push(h);
                out_slots[idx] = h;
            }
            Ok(())
        })();
        if let Err(err) = write_res {
            for h in inserted {
                let _ = remove_tensor(h);
            }
            for slot in out_slots.iter_mut() {
                *slot = 0;
            }
            return Err(err);
        }
        Ok(inserted.len() as i64)
    })
}

/// Saves an `ExportedProgram` bundle (`program.json` + `weights.safetensors`) to `dir_path`.
///
/// # Safety
/// `dir_path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_exported_program_save(prog: u64, dir_path: *const c_char) -> i32 {
    catch_status(|| {
        let dir = unsafe { read_cstr(dir_path, "dir_path")? };
        with_exported_program(prog, |p| p.save_bundle(Path::new(dir)))
    })
}

/// Loads an `ExportedProgram` bundle from `dir_path`, placing lifted parameters on `device`.
///
/// # Safety
/// `dir_path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_exported_program_load(dir_path: *const c_char, device: i32) -> u64 {
    catch_handle(|| {
        let dir = unsafe { read_cstr(dir_path, "dir_path")? };
        let dev = decode_device(device)?;
        let prog = ExportedProgram::load_bundle_on_device(Path::new(dir), dev)?;
        insert_exported_program(prog)
    })
}

/// Releases an `ExportedProgram` handle.
#[no_mangle]
pub extern "C" fn fire_exported_program_free(prog: u64) -> i32 {
    catch_status(|| remove_exported_program(prog))
}

/// Exports an `ExportedProgram` to ONNX `ModelProto` binary protobuf bytes stored in a blob handle.
#[no_mangle]
pub extern "C" fn fire_export_onnx_to_blob(prog: u64, opset: i64) -> u64 {
    catch_handle(|| {
        let bytes = with_exported_program(prog, |p| export_onnx_bytes(p, opset))?;
        insert_blob(bytes)
    })
}

/// Exports an `ExportedProgram` directly to an `.onnx` file on disk.
///
/// # Safety
/// `file_path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_export_onnx_file(
    prog: u64,
    file_path: *const c_char,
    opset: i64,
) -> i32 {
    catch_status(|| {
        let path = unsafe { read_cstr(file_path, "file_path")? };
        with_exported_program(prog, |p| export_onnx_file(p, Path::new(path), opset))
    })
}

/// Returns the byte length of an opaque binary blob handle, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_blob_len(blob: u64) -> i64 {
    catch_i64(|| with_blob(blob, |b| Ok(b.len() as i64)))
}

/// Copies the contents of a binary blob handle into caller buffer `dst[0..len]`.
///
/// # Safety
/// `dst` must be valid for writes of `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_blob_copy(blob: u64, dst: *mut u8, len: usize) -> i32 {
    catch_status(|| {
        let out = unsafe { write_slice(dst, len, "dst")? };
        with_blob(blob, |b| {
            if len < b.len() {
                return Err(FireError::InvalidArgument(format!(
                    "fire_blob_copy: buffer len ({len}) is smaller than blob len ({})",
                    b.len()
                )));
            }
            out[..b.len()].copy_from_slice(b);
            Ok(())
        })
    })
}

/// Releases an opaque binary blob handle.
#[no_mangle]
pub extern "C" fn fire_blob_free(blob: u64) -> i32 {
    catch_status(|| remove_blob(blob))
}

/// Parses and structurally inspects raw ONNX `ModelProto` bytes, returning a JSON summary
/// (must be freed with `fire_string_free`).
///
/// # Safety
/// `buf` must be valid for reads of `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_inspect_onnx_bytes(buf: *const u8, len: usize) -> *mut c_char {
    catch_cstring(|| {
        let bytes = unsafe { read_slice(buf, len, "buf")? };
        let summary = inspect_onnx_bytes(bytes)?;
        Ok(json!({
            "ir_version": summary.ir_version,
            "producer_name": summary.producer_name,
            "opset_version": summary.opset_version,
            "graph_name": summary.graph_name,
            "num_nodes": summary.num_nodes,
            "op_types": summary.op_types,
            "num_initializers": summary.num_initializers,
            "input_names": summary.input_names,
            "output_names": summary.output_names,
        })
        .to_string())
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, CString};
    use std::ptr;

    use fire_tensor::Tensor;
    use fire_types::Device;

    use super::*;
    use crate::compile_api::{
        fire_graph_binary, fire_graph_input, fire_graph_matmul, fire_graph_new, fire_graph_unary,
        fire_string_free,
    };
    use crate::handles::insert_tensor;

    fn make_f32(vals: &[f32], shape: &[usize]) -> u64 {
        let t = Tensor::from_f32(vals, shape, Device::Cpu).unwrap();
        insert_tensor(t).unwrap()
    }

    fn make_i32(vals: &[i32], shape: &[usize]) -> u64 {
        let t = Tensor::from_i32(vals, shape, Device::Cpu).unwrap();
        insert_tensor(t).unwrap()
    }

    #[test]
    fn test_distributions_and_gumbel_softmax_ffi() {
        let loc = make_f32(&[0.0, 1.0], &[2]);
        let scale = make_f32(&[1.0, 2.0], &[2]);
        let val = make_f32(&[0.5, 1.0], &[2]);
        let prob = make_f32(&[0.5, 0.5], &[2]);

        let d0 = fire_dist_new(0, loc, scale, 0);
        let d1 = fire_dist_new(0, loc, scale, 0);
        assert_ne!(d0, 0);
        assert_ne!(d1, 0);

        let mean_h = fire_dist_mean(d0);
        let var_h = fire_dist_variance(d0);
        let ent_h = fire_dist_entropy(d0);
        let lp_h = fire_dist_log_prob(d0, val);
        let cdf_h = fire_dist_cdf(d0, val);
        let icdf_h = fire_dist_icdf(d0, prob);
        let kl_h = fire_dist_kl_divergence(d0, d1);
        assert_ne!(mean_h, 0);
        assert_ne!(var_h, 0);
        assert_ne!(ent_h, 0);
        assert_ne!(lp_h, 0);
        assert_ne!(cdf_h, 0);
        assert_ne!(icdf_h, 0);
        assert_ne!(kl_h, 0);
        let kl_vals = get_tensor(kl_h).unwrap().to_f32_vec().unwrap();
        assert!(kl_vals.iter().all(|&v| v.abs() < 1e-6));

        let sample_shape = [3usize];
        let s_h = unsafe { fire_dist_sample(d0, sample_shape.as_ptr(), 1, 0, 1) };
        assert_ne!(s_h, 0);
        assert_eq!(get_tensor(s_h).unwrap().dims(), &[3, 2]);

        let logits = make_f32(&[0.1, 0.5, -0.3], &[3]);
        let gumbels = make_f32(&[0.2, -0.1, 0.4], &[3]);
        let gs = fire_gumbel_softmax(logits, 1.0, 0, -1, gumbels, 0);
        assert_ne!(gs, 0);
        let gs_sum: f32 = get_tensor(gs).unwrap().to_f32_vec().unwrap().iter().sum();
        assert!((gs_sum - 1.0).abs() < 1e-5);

        assert_eq!(fire_dist_free(d0), 0);
        assert_eq!(fire_dist_free(d1), 0);
        for h in [
            loc, scale, val, prob, mean_h, var_h, ent_h, lp_h, cdf_h, icdf_h, kl_h, s_h, logits,
            gumbels, gs,
        ] {
            let _ = remove_tensor(h);
        }
    }

    #[test]
    fn test_sparse_and_nested_ffi() {
        let idx = make_i32(&[0, 1, 0, 1, 0, 1], &[2, 3]);
        let vals = make_f32(&[1.0, 2.0, 3.0], &[3]);
        let shape = [2usize, 2];
        let coo = unsafe { fire_sparse_coo_new(idx, vals, shape.as_ptr(), 2) };
        assert_ne!(coo, 0);
        let coal = fire_sparse_coo_coalesce(coo);
        assert_ne!(coal, 0);
        let dense = fire_sparse_coo_to_dense(coal);
        assert_eq!(
            get_tensor(dense).unwrap().to_f32_vec().unwrap(),
            vec![0.0, 4.0, 2.0, 0.0]
        );
        let csr = fire_sparse_coo_to_csr(coal);
        assert_ne!(csr, 0);
        let dense_b = make_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let spmm_h = fire_sparse_csr_spmm(csr, dense_b);
        assert_eq!(
            get_tensor(spmm_h).unwrap().to_f32_vec().unwrap(),
            vec![0.0, 4.0, 2.0, 0.0]
        );
        let bias = make_f32(&[1.0, 1.0, 1.0, 1.0], &[2, 2]);
        let addmm_h = fire_sparse_csr_addmm(bias, csr, dense_b, 1.0, 2.0);
        assert_eq!(
            get_tensor(addmm_h).unwrap().to_f32_vec().unwrap(),
            vec![1.0, 9.0, 5.0, 1.0]
        );
        let coo_back = fire_sparse_csr_to_coo(csr);
        assert_ne!(coo_back, 0);
        let _ = fire_sparse_coo_free(coo);
        let _ = fire_sparse_coo_free(coal);
        let _ = fire_sparse_coo_free(coo_back);
        let _ = fire_sparse_csr_free(csr);

        // NestedTensor + varlen SDPA
        let s0 = make_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 1, 2]);
        let s1 = make_f32(&[5.0, 6.0], &[1, 1, 2]);
        let seqs = [s0, s1];
        let nt = unsafe { fire_nested_new(seqs.as_ptr(), 2) };
        assert_eq!(fire_nested_len(nt), 2);
        let padded = fire_nested_to_padded(nt, -1.0, -1);
        assert_eq!(get_tensor(padded).unwrap().dims(), &[2, 2, 1, 2]);
        let lengths = [2usize, 1];
        let nt2 = unsafe { fire_nested_from_padded(padded, lengths.as_ptr(), 2) };
        assert_eq!(fire_nested_len(nt2), 2);
        let sdpa = fire_nested_varlen_sdpa(nt, nt, nt, 1, 0, 0.0);
        assert_ne!(sdpa, 0);
        let mut unbound = [0u64; 2];
        assert_eq!(
            unsafe { fire_nested_unbind(sdpa, unbound.as_mut_ptr(), 2) },
            2
        );
        assert_eq!(get_tensor(unbound[0]).unwrap().dims(), &[2, 1, 2]);
        assert_eq!(get_tensor(unbound[1]).unwrap().dims(), &[1, 1, 2]);

        let _ = fire_nested_free(nt);
        let _ = fire_nested_free(nt2);
        let _ = fire_nested_free(sdpa);
        for h in [
            idx, vals, dense, dense_b, spmm_h, bias, addmm_h, s0, s1, padded, unbound[0],
            unbound[1],
        ] {
            let _ = remove_tensor(h);
        }
    }

    #[test]
    fn test_profiler_export_and_onnx_ffi() {
        let sess = fire_profiler_start();
        assert_ne!(sess, 0);
        let scope = CString::new("mlp_fwd").unwrap();
        assert_eq!(
            unsafe { fire_profiler_record_scope(sess, scope.as_ptr(), 120, 4096) },
            0
        );
        let summary_ptr = fire_profiler_summary_json(sess);
        assert!(!summary_ptr.is_null());
        let summary_str = unsafe { CStr::from_ptr(summary_ptr) }
            .to_str()
            .unwrap()
            .to_string();
        unsafe { fire_string_free(summary_ptr) };
        assert!(summary_str.contains("mlp_fwd"));

        let trace_ptr = fire_profiler_stop_and_json(sess);
        assert!(!trace_ptr.is_null());
        let trace_str = unsafe { CStr::from_ptr(trace_ptr) }
            .to_str()
            .unwrap()
            .to_string();
        unsafe { fire_string_free(trace_ptr) };
        assert!(trace_str.contains("traceEvents"));
        assert_eq!(fire_profiler_free(sess), 0);

        // ExportedProgram + dynamic batch + ONNX blob & inspection
        let g = fire_graph_new();
        let x_sh = [2usize, 4];
        let w_sh = [4usize, 3];
        let b_sh = [3usize];
        let x_id = unsafe { fire_graph_input(g, x_sh.as_ptr(), 2, 0) } as usize;
        let w_id = unsafe { fire_graph_input(g, w_sh.as_ptr(), 2, 0) } as usize;
        let b_id = unsafe { fire_graph_input(g, b_sh.as_ptr(), 1, 0) } as usize;
        let mm = fire_graph_matmul(g, x_id, w_id) as usize;
        let added = fire_graph_binary(g, 0, mm, b_id) as usize;
        let out_id = fire_graph_unary(g, 8, added) as usize; // Relu

        let w = make_f32(&[0.5; 12], &[4, 3]);
        let b = make_f32(&[0.1; 3], &[3]);
        let pname0 = CString::new("weight").unwrap();
        let pname1 = CString::new("bias").unwrap();
        let pnames = [pname0.as_ptr(), pname1.as_ptr()];
        let phandles = [w, b];
        let specs = CString::new(r#"[{"name":"x","dtype":"f32","shape":["B",4]}]"#).unwrap();
        let constraints =
            CString::new(r#"[{"input_index":0,"dim":0,"name":"B","min":1,"max":8}]"#).unwrap();

        let prog = unsafe {
            fire_export_program(
                g,
                out_id,
                pnames.as_ptr(),
                phandles.as_ptr(),
                2,
                specs.as_ptr(),
                constraints.as_ptr(),
            )
        };
        assert_ne!(prog, 0);

        // Run with dynamic batch B = 3
        let x_dyn = make_f32(&[1.0; 12], &[3, 4]);
        let mut outs = [0u64; 1];
        let n_out = unsafe { fire_exported_program_run(prog, &x_dyn, 1, outs.as_mut_ptr(), 1) };
        assert_eq!(n_out, 1);
        assert_eq!(get_tensor(outs[0]).unwrap().dims(), &[3, 3]);

        // Out-of-bounds batch B = 10 rejected
        let x_bad = make_f32(&[1.0; 40], &[10, 4]);
        let bad_res = unsafe { fire_exported_program_run(prog, &x_bad, 1, outs.as_mut_ptr(), 1) };
        assert_eq!(bad_res, -1);

        // Export to ONNX blob and inspect
        let blob = fire_export_onnx_to_blob(prog, 18);
        assert_ne!(blob, 0);
        let blen = fire_blob_len(blob);
        assert!(blen > 0);
        let mut buf = vec![0u8; blen as usize];
        assert_eq!(
            unsafe { fire_blob_copy(blob, buf.as_mut_ptr(), buf.len()) },
            0
        );
        assert_eq!(fire_blob_free(blob), 0);

        let inspect_ptr = unsafe { fire_inspect_onnx_bytes(buf.as_ptr(), buf.len()) };
        assert!(!inspect_ptr.is_null());
        let inspect_str = unsafe { CStr::from_ptr(inspect_ptr) }
            .to_str()
            .unwrap()
            .to_string();
        unsafe { fire_string_free(inspect_ptr) };
        let parsed: Value = serde_json::from_str(&inspect_str).unwrap();
        assert_eq!(parsed["opset_version"].as_i64(), Some(18));
        assert_eq!(parsed["num_initializers"].as_u64(), Some(2));

        // Null pointer validation returns error cleanly (never panics)
        assert_eq!(
            unsafe { fire_inspect_onnx_bytes(ptr::null(), 4) },
            ptr::null_mut()
        );

        assert_eq!(fire_exported_program_free(prog), 0);
        for h in [w, b, x_dyn, x_bad, outs[0]] {
            let _ = remove_tensor(h);
        }
    }
}
