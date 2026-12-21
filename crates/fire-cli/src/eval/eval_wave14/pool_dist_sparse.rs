//! Wave 14 pooling, activation, sparse BSR/BSC/2:4, sampled_addmm, and alias handlers.

use fire_distributions::gumbel_softmax;
use fire_sparse::{
    bsc_mm, bsr_addmm, bsr_mm, sampled_addmm, semi_structured_mm, SparseBscTensor, SparseBsrTensor,
    SparseCsrTensor, SparseSemiStructuredTensor,
};
use fire_tensor::ops::complex_fft::{imag, real};
use fire_tensor::ops::flex_attn::{
    conv_tbc, fractional_max_pool2d_with_indices, fractional_max_pool3d_with_indices, rrelu,
    threshold,
};
use fire_tensor::ops::linalg_dropin::linalg_multi_dot;
use fire_tensor::ops::linalg_full::{matrix_norm, MatrixNormOrd};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator, Shape};
use serde_json::{json, Map, Value};

use super::super::{opt_bool, opt_f64, opt_isize, req_field};
use super::{
    canon_f64, canon_tensor, check_nonneg_ints, extract_f64_vec, make_w14_tensor, opt_i64, opt_str,
    parse_i64_list, req_f64, req_i64, require_grad, resolve_dtype, to_i64_vec, validate_dim,
    want_grads, weighted_loss,
};

fn canon_dtype_name(dt: DType) -> &'static str {
    match dt {
        DType::F64 => "float64",
        DType::F32 => "float32",
        DType::F16 => "float16",
        DType::BF16 => "bfloat16",
        DType::F8E4M3Fn => "float8_e4m3fn",
        DType::F8E5M2 => "float8_e5m2",
        DType::Complex64 => "complex64",
        DType::Complex128 => "complex128",
        DType::I64 => "int64",
        DType::I32 => "int32",
        DType::I16 => "int16",
        DType::I8 => "int8",
        DType::U64 => "uint64",
        DType::U32 => "uint32",
        DType::U16 => "uint16",
        DType::U8 => "uint8",
        DType::Bool => "bool",
    }
}

fn canon_complex(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re = real(t)?;
    let im = imag(t)?;
    Ok((canon_tensor(&re)?, canon_tensor(&im)?))
}

fn complex_weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    let numel = out.numel();
    let r_dt = if out.dtype() == DType::Complex128 {
        DType::F64
    } else {
        DType::F32
    };
    let mut re_v = Vec::with_capacity(numel);
    let mut im_v = Vec::with_capacity(numel);
    for i in 0..numel {
        let angle = ((i + 1) as f64) * 0.37 + 91.0 * 1.13;
        re_v.push(angle.sin());
        im_v.push(angle.cos());
    }
    let (w_re, w_im) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
        if r_dt == DType::F64 {
            Ok((
                Tensor::from_f64(&re_v, out.dims(), out.device())?,
                Tensor::from_f64(&im_v, out.dims(), out.device())?,
            ))
        } else {
            let re32: Vec<f32> = re_v.iter().map(|&v| v as f32).collect();
            let im32: Vec<f32> = im_v.iter().map(|&v| v as f32).collect();
            Ok((
                Tensor::from_f32(&re32, out.dims(), out.device())?,
                Tensor::from_f32(&im32, out.dims(), out.device())?,
            ))
        }
    })?;
    let r = real(out)?.mul(&w_re)?;
    let im = imag(out)?.mul(&w_im)?;
    r.add(&im)?.sum_dims(&[], false)
}

/// 5. `w14_conv_tbc`
pub(super) fn eval_w14_conv_tbc(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_grads(payload)?;
    let mut inp = make_w14_tensor(req_field(payload, "input")?, device)?;
    let mut w = make_w14_tensor(req_field(payload, "weight")?, device)?;
    let mut b = make_w14_tensor(req_field(payload, "bias")?, device)?;
    let pad_i = opt_i64(payload, "pad", 0)?;
    if pad_i < 0 {
        return Err(FireError::InvalidArgument(format!(
            "conv_tbc pad must be >= 0, got {pad_i}"
        )));
    }
    let pad = pad_i as usize;
    if inp.rank() != 3 || w.rank() != 3 || b.rank() != 1 {
        return Err(FireError::ShapeMismatch(
            "conv_tbc expects input[T,B,Cin], weight[K,Cin,Cout], bias[Cout]".into(),
        ));
    }
    if inp.dims()[2] != w.dims()[1] || w.dims()[2] != b.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc channel mismatch: input={}, weight={}, bias={}",
            inp.shape(),
            w.shape(),
            b.shape()
        )));
    }
    if inp.dims()[0] + 2 * pad < w.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc padded time {} < kernel {}",
            inp.dims()[0] + 2 * pad,
            w.dims()[0]
        )));
    }

    if bwd {
        inp = inp.detach().clone_tensor()?.with_requires_grad(true);
        w = w.detach().clone_tensor()?.with_requires_grad(true);
        b = b.detach().clone_tensor()?.with_requires_grad(true);
    }

    let out = conv_tbc(&inp, &w, &b, pad)?;
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_input".into(),
            json!(canon_tensor(&require_grad(&inp, "input")?)?),
        );
        res.insert(
            "grad_weight".into(),
            json!(canon_tensor(&require_grad(&w, "weight")?)?),
        );
        res.insert(
            "grad_bias".into(),
            json!(canon_tensor(&require_grad(&b, "bias")?)?),
        );
    }
    Ok(Value::Object(res))
}

/// 6. `w14_fractional_max_pool`
pub(super) fn eval_w14_fractional_max_pool(payload: &Value, device: Device) -> FireResult<Value> {
    let dims_i = req_i64(payload, "dims")?;
    if dims_i != 2 && dims_i != 3 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool dims must be 2 or 3, got {dims_i}"
        )));
    }
    let dims = dims_i as usize;
    let bwd = want_grads(payload)?;
    let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
    if x.rank() != dims + 2 {
        return Err(FireError::ShapeMismatch(format!(
            "Expected {}D input, got {}",
            dims + 2,
            x.shape()
        )));
    }
    let ks = parse_i64_list(req_field(payload, "kernel_size")?, "kernel_size")?;
    let osize = parse_i64_list(req_field(payload, "output_size")?, "output_size")?;
    if ks.len() != dims
        || osize.len() != dims
        || ks.iter().any(|&v| v <= 0)
        || osize.iter().any(|&v| v <= 0)
    {
        return Err(FireError::InvalidArgument(format!(
            "Invalid kernel_size={ks:?} or output_size={osize:?}"
        )));
    }
    for i in 0..dims {
        let req_len = (osize[i] as usize) + (ks[i] as usize) - 1;
        if req_len > x.dims()[2 + i] {
            return Err(FireError::InvalidArgument(format!(
                "output_size[{i}]+kernel_size[{i}]-1={req_len} exceeds input dim {}",
                x.dims()[2 + i]
            )));
        }
    }
    let rs = make_w14_tensor(req_field(payload, "random_samples")?, device)?;
    let exp_rs = [x.dims()[0], x.dims()[1], dims];
    if rs.dims() != exp_rs {
        return Err(FireError::ShapeMismatch(format!(
            "random_samples shape {:?} != {exp_rs:?}",
            rs.dims()
        )));
    }
    let rs_vals = extract_f64_vec(&rs)?;
    if rs_vals.iter().any(|&v| !(0.0..1.0).contains(&v)) {
        return Err(FireError::InvalidArgument(
            "random_samples values must be in [0, 1)".into(),
        ));
    }

    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }

    let (out, idx) = if dims == 2 {
        fractional_max_pool2d_with_indices(
            &x,
            [ks[0] as usize, ks[1] as usize],
            [osize[0] as usize, osize[1] as usize],
            Some(&rs),
            None,
        )?
    } else {
        fractional_max_pool3d_with_indices(
            &x,
            [ks[0] as usize, ks[1] as usize, ks[2] as usize],
            [osize[0] as usize, osize[1] as usize, osize[2] as usize],
            Some(&rs),
            None,
        )?
    };

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));
    res.insert("indices_shape".into(), json!(idx.dims()));
    res.insert("indices".into(), json!(to_i64_vec(&idx)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor(&require_grad(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

/// 7. `w14_rrelu_threshold`
pub(super) fn eval_w14_rrelu_threshold(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;
    let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }

    let out = match fn_name {
        "threshold" => {
            let thresh = req_f64(payload, "threshold")?;
            let val = req_f64(payload, "value")?;
            threshold(&x, thresh, val)?
        }
        "rrelu" => {
            let lower = opt_f64(payload, "lower", 0.125)?;
            let upper = opt_f64(payload, "upper", 1.0 / 3.0)?;
            if lower > upper {
                return Err(FireError::InvalidArgument(format!(
                    "rrelu requires lower <= upper, got lower={lower}, upper={upper}"
                )));
            }
            rrelu(&x, lower, upper, false, None)?
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown w14_rrelu_threshold fn '{other}'"
            )));
        }
    };

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor(&require_grad(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

fn parse_pos_blocksize(payload: &Value, ctx: &str) -> FireResult<(usize, usize)> {
    let bs = parse_i64_list(req_field(payload, "blocksize")?, "blocksize")?;
    if bs.len() != 2 || bs[0] <= 0 || bs[1] <= 0 {
        return Err(FireError::InvalidArgument(format!(
            "{ctx} requires positive 2-element blocksize"
        )));
    }
    Ok((bs[0] as usize, bs[1] as usize))
}

/// 8. `w14_sparse_bsr`
pub(super) fn eval_w14_sparse_bsr(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;

    match fn_name {
        "to_sparse_bsr" => {
            let dense = make_w14_tensor(req_field(payload, "dense")?, device)?;
            let (br, bc) = parse_pos_blocksize(payload, "to_sparse_bsr")?;
            if dense.rank() != 2 {
                return Err(FireError::InvalidArgument(
                    "to_sparse_bsr requires 2D dense tensor".into(),
                ));
            }
            if !dense.dims()[0].is_multiple_of(br) || !dense.dims()[1].is_multiple_of(bc) {
                return Err(FireError::ShapeMismatch(format!(
                    "Shape {:?} not divisible by blocksize [{br}, {bc}]",
                    dense.dims()
                )));
            }
            let bsr = SparseBsrTensor::from_dense(&dense, (br, bc))?;
            Ok(json!({
                "shape": bsr.shape().dims(),
                "blocksize": [br, bc],
                "crow_indices": to_i64_vec(bsr.crow_indices())?,
                "col_indices": to_i64_vec(bsr.col_indices())?,
                "values_shape": bsr.values().dims(),
                "values": canon_tensor(bsr.values())?,
                "dense_values": canon_tensor(&bsr.to_dense()?)?,
            }))
        }
        "to_dense" => {
            let crow_v = parse_i64_list(req_field(payload, "crow_indices")?, "crow_indices")?;
            let col_v = parse_i64_list(req_field(payload, "col_indices")?, "col_indices")?;
            let crow = Tensor::from_i64(&crow_v, &[crow_v.len()], device)?;
            let col = Tensor::from_i64(&col_v, &[col_v.len()], device)?;
            let vals = make_w14_tensor(req_field(payload, "values")?, device)?;
            let size = check_nonneg_ints(payload.get("size"), "size")?;
            let bsr = SparseBsrTensor::new(crow, col, vals, Shape::try_new(&size)?)
                .map_err(|e| FireError::ShapeMismatch(e.to_string()))?;
            let dense = bsr
                .to_dense()
                .map_err(|e| FireError::ShapeMismatch(e.to_string()))?;
            Ok(json!({
                "shape": dense.dims(),
                "values": canon_tensor(&dense)?,
            }))
        }
        "bsr_mm" | "bsr_addmm" => {
            let dense_a = make_w14_tensor(req_field(payload, "dense_a")?, device)?;
            let mut dense_b = make_w14_tensor(req_field(payload, "dense_b")?, device)?;
            let (br, bc) = parse_pos_blocksize(payload, fn_name)?;
            if dense_a.rank() != 2 || dense_b.rank() != 2 {
                return Err(FireError::InvalidArgument(format!(
                    "{fn_name} requires 2D matrices"
                )));
            }
            if !dense_a.dims()[0].is_multiple_of(br) || !dense_a.dims()[1].is_multiple_of(bc) {
                return Err(FireError::ShapeMismatch(format!(
                    "dense_a {:?} not divisible by blocksize [{br}, {bc}]",
                    dense_a.dims()
                )));
            }
            if dense_a.dims()[1] != dense_b.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "matmul shape mismatch {:?} @ {:?}",
                    dense_a.dims(),
                    dense_b.dims()
                )));
            }

            let bsr_raw = SparseBsrTensor::from_dense(&dense_a, (br, bc))?;
            let nnz_b = bsr_raw.nnz_blocks();
            let bsr_vals = if bwd {
                bsr_raw
                    .values()
                    .detach()
                    .clone_tensor()?
                    .with_requires_grad(true)
            } else {
                bsr_raw.values().clone()
            };
            let bsr = SparseBsrTensor::new(
                bsr_raw.crow_indices().clone(),
                bsr_raw.col_indices().clone(),
                bsr_vals.clone(),
                bsr_raw.shape().clone(),
            )?;
            if bwd {
                dense_b = dense_b.detach().clone_tensor()?.with_requires_grad(true);
            }

            if fn_name == "bsr_mm" {
                let out = bsr_mm(&bsr, &dense_b)?;
                let mut res = Map::new();
                res.insert("shape".into(), json!(out.dims()));
                res.insert("nnz_blocks".into(), json!(nnz_b));
                res.insert("values".into(), json!(canon_tensor(&out)?));
                if bwd {
                    weighted_loss(&out)?.backward()?;
                    res.insert(
                        "grad_bsr_values".into(),
                        json!(canon_tensor(&require_grad(&bsr_vals, "bsr_values")?)?),
                    );
                    res.insert(
                        "grad_b".into(),
                        json!(canon_tensor(&require_grad(&dense_b, "b")?)?),
                    );
                }
                return Ok(Value::Object(res));
            }

            let mut bias = make_w14_tensor(req_field(payload, "bias")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            let exp_bias = [dense_a.dims()[0], dense_b.dims()[1]];
            if bias.dims() != exp_bias {
                return Err(FireError::ShapeMismatch(format!(
                    "bias shape {:?} != {exp_bias:?}",
                    bias.dims()
                )));
            }
            if bwd {
                bias = bias.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = bsr_addmm(&bias, &bsr, &dense_b, beta, alpha)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("nnz_blocks".into(), json!(nnz_b));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_bias".into(),
                    json!(canon_tensor(&require_grad(&bias, "bias")?)?),
                );
                res.insert(
                    "grad_bsr_values".into(),
                    json!(canon_tensor(&require_grad(&bsr_vals, "bsr_values")?)?),
                );
                res.insert(
                    "grad_b".into(),
                    json!(canon_tensor(&require_grad(&dense_b, "b")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_sparse_bsr fn '{other}'"
        ))),
    }
}

/// 9. `w14_sparse_bsc`
pub(super) fn eval_w14_sparse_bsc(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;

    match fn_name {
        "to_sparse_bsc" => {
            let dense = make_w14_tensor(req_field(payload, "dense")?, device)?;
            let (br, bc) = parse_pos_blocksize(payload, "to_sparse_bsc")?;
            if dense.rank() != 2 {
                return Err(FireError::InvalidArgument(
                    "to_sparse_bsc requires 2D dense tensor".into(),
                ));
            }
            if !dense.dims()[0].is_multiple_of(br) || !dense.dims()[1].is_multiple_of(bc) {
                return Err(FireError::ShapeMismatch(format!(
                    "Shape {:?} not divisible by blocksize [{br}, {bc}]",
                    dense.dims()
                )));
            }
            let bsc = SparseBscTensor::from_dense(&dense, (br, bc))?;
            Ok(json!({
                "shape": bsc.shape().dims(),
                "blocksize": [br, bc],
                "ccol_indices": to_i64_vec(bsc.ccol_indices())?,
                "row_indices": to_i64_vec(bsc.row_indices())?,
                "values_shape": bsc.values().dims(),
                "values": canon_tensor(bsc.values())?,
                "dense_values": canon_tensor(&bsc.to_dense()?)?,
            }))
        }
        "to_dense" => {
            let ccol_v = parse_i64_list(req_field(payload, "ccol_indices")?, "ccol_indices")?;
            let row_v = parse_i64_list(req_field(payload, "row_indices")?, "row_indices")?;
            let ccol = Tensor::from_i64(&ccol_v, &[ccol_v.len()], device)?;
            let row = Tensor::from_i64(&row_v, &[row_v.len()], device)?;
            let vals = make_w14_tensor(req_field(payload, "values")?, device)?;
            let size = check_nonneg_ints(payload.get("size"), "size")?;
            let bsc = SparseBscTensor::new(ccol, row, vals, Shape::try_new(&size)?)
                .map_err(|e| FireError::ShapeMismatch(e.to_string()))?;
            let dense = bsc
                .to_dense()
                .map_err(|e| FireError::ShapeMismatch(e.to_string()))?;
            Ok(json!({
                "shape": dense.dims(),
                "values": canon_tensor(&dense)?,
            }))
        }
        "bsc_mm" => {
            let dense_a = make_w14_tensor(req_field(payload, "dense_a")?, device)?;
            let mut dense_b = make_w14_tensor(req_field(payload, "dense_b")?, device)?;
            let (br, bc) = parse_pos_blocksize(payload, "bsc_mm")?;
            if dense_a.rank() != 2 || dense_b.rank() != 2 {
                return Err(FireError::InvalidArgument(
                    "bsc_mm requires 2D matrices".into(),
                ));
            }
            if !dense_a.dims()[0].is_multiple_of(br) || !dense_a.dims()[1].is_multiple_of(bc) {
                return Err(FireError::ShapeMismatch(format!(
                    "dense_a {:?} not divisible by blocksize [{br}, {bc}]",
                    dense_a.dims()
                )));
            }
            if dense_a.dims()[1] != dense_b.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "matmul shape mismatch {:?} @ {:?}",
                    dense_a.dims(),
                    dense_b.dims()
                )));
            }

            let bsc_raw = SparseBscTensor::from_dense(&dense_a, (br, bc))?;
            let nnz_b = bsc_raw.nnz_blocks();
            let bsc_vals = if bwd {
                bsc_raw
                    .values()
                    .detach()
                    .clone_tensor()?
                    .with_requires_grad(true)
            } else {
                bsc_raw.values().clone()
            };
            let bsc = SparseBscTensor::new(
                bsc_raw.ccol_indices().clone(),
                bsc_raw.row_indices().clone(),
                bsc_vals.clone(),
                bsc_raw.shape().clone(),
            )?;
            if bwd {
                dense_b = dense_b.detach().clone_tensor()?.with_requires_grad(true);
            }

            let out = bsc_mm(&bsc, &dense_b)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("nnz_blocks".into(), json!(nnz_b));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_bsc_values".into(),
                    json!(canon_tensor(&require_grad(&bsc_vals, "bsc_values")?)?),
                );
                res.insert(
                    "grad_b".into(),
                    json!(canon_tensor(&require_grad(&dense_b, "b")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_sparse_bsc fn '{other}'"
        ))),
    }
}

/// 10. `w14_sampled_addmm`
pub(super) fn eval_w14_sampled_addmm(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_grads(payload)?;
    let mut mat1 = make_w14_tensor(req_field(payload, "mat1")?, device)?;
    let mut mat2 = make_w14_tensor(req_field(payload, "mat2")?, device)?;
    let beta = opt_f64(payload, "beta", 1.0)?;
    let alpha = opt_f64(payload, "alpha", 1.0)?;

    let (crow, col, mut csr_vals, size) = if let Some(cd_spec) = payload.get("csr_dense") {
        let csr_dense = make_w14_tensor(cd_spec, device)?;
        if csr_dense.rank() != 2 {
            return Err(FireError::ShapeMismatch("csr_dense must be 2D".into()));
        }
        let csr_raw = SparseCsrTensor::from_dense(&csr_dense)?;
        (
            csr_raw.crow_indices().clone(),
            csr_raw.col_indices().clone(),
            csr_raw.values().detach().clone_tensor()?,
            csr_raw.shape().clone(),
        )
    } else {
        let crow_v = parse_i64_list(req_field(payload, "crow_indices")?, "crow_indices")?;
        let col_v = parse_i64_list(req_field(payload, "col_indices")?, "col_indices")?;
        let crow = Tensor::from_i64(&crow_v, &[crow_v.len()], device)?;
        let col = Tensor::from_i64(&col_v, &[col_v.len()], device)?;
        let vals = make_w14_tensor(req_field(payload, "csr_values")?, device)?
            .detach()
            .clone_tensor()?;
        let sz = check_nonneg_ints(payload.get("size"), "size")?;
        (crow, col, vals, Shape::try_new(&sz)?)
    };

    if mat1.rank() != 2 || mat2.rank() != 2 || size.rank() != 2 {
        return Err(FireError::ShapeMismatch(
            "sampled_addmm requires 2D csr, mat1, mat2".into(),
        ));
    }
    if mat1.dims()[0] != size.dims()[0]
        || mat2.dims()[1] != size.dims()[1]
        || mat1.dims()[1] != mat2.dims()[0]
    {
        return Err(FireError::ShapeMismatch(format!(
            "sampled_addmm shape mismatch: csr={size}, mat1={}, mat2={}",
            mat1.shape(),
            mat2.shape()
        )));
    }

    if bwd {
        csr_vals = csr_vals.with_requires_grad(true);
        mat1 = mat1.detach().clone_tensor()?.with_requires_grad(true);
        mat2 = mat2.detach().clone_tensor()?.with_requires_grad(true);
    }

    let csr = SparseCsrTensor::new(crow, col, csr_vals.clone(), size)?;
    let out = sampled_addmm(&csr, &mat1, &mat2, beta, alpha)?;

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.shape().dims()));
    res.insert(
        "crow_indices".into(),
        json!(to_i64_vec(out.crow_indices())?),
    );
    res.insert("col_indices".into(), json!(to_i64_vec(out.col_indices())?));
    res.insert("values".into(), json!(canon_tensor(out.values())?));
    res.insert(
        "dense_values".into(),
        json!(canon_tensor(&out.to_dense()?)?),
    );

    if bwd {
        weighted_loss(out.values())?.backward()?;
        res.insert(
            "grad_csr_values".into(),
            json!(canon_tensor(&require_grad(&csr_vals, "csr_values")?)?),
        );
        res.insert(
            "grad_mat1".into(),
            json!(canon_tensor(&require_grad(&mat1, "mat1")?)?),
        );
        res.insert(
            "grad_mat2".into(),
            json!(canon_tensor(&require_grad(&mat2, "mat2")?)?),
        );
    }
    Ok(Value::Object(res))
}

/// 11. `w14_semi_structured_2_4`
pub(super) fn eval_w14_semi_structured_2_4(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;

    match fn_name {
        "prune_to_dense" => {
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            if x.rank() != 2 || x.dims()[1] == 0 || !x.dims()[1].is_multiple_of(4) {
                return Err(FireError::ShapeMismatch(format!(
                    "2:4 semi-structured expects 2D [M, K] with K > 0 and K % 4 == 0, got {}",
                    x.shape()
                )));
            }
            let ss = SparseSemiStructuredTensor::from_dense(&x, true)?;
            let pruned = ss.to_dense()?;
            let comp = ss.compressed_values();
            let meta_bytes = ss.metadata().to_bytes()?;
            let all_2 = meta_bytes
                .iter()
                .all(|&b| (b & 0b11) < ((b >> 2) & 0b11) && (b >> 4) == 0);
            Ok(json!({
                "shape": pruned.dims(),
                "values": canon_tensor(&pruned)?,
                "compressed_shape": comp.dims(),
                "compressed_values": canon_tensor(comp)?,
                "nnz_per_group_all_2": all_2,
            }))
        }
        "mm" => {
            let mut a = make_w14_tensor(req_field(payload, "a")?, device)?;
            let mut b = make_w14_tensor(req_field(payload, "b")?, device)?;
            if a.rank() != 2 || a.dims()[1] == 0 || !a.dims()[1].is_multiple_of(4) {
                return Err(FireError::ShapeMismatch(format!(
                    "2:4 semi-structured expects 2D [M, K] with K > 0 and K % 4 == 0, got {}",
                    a.shape()
                )));
            }
            if b.rank() != 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "semi_structured mm expects 2D b, got {}",
                    b.shape()
                )));
            }
            if a.dims()[1] != b.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "mm shape mismatch {} @ {}",
                    a.shape(),
                    b.shape()
                )));
            }
            if bwd {
                a = a.detach().clone_tensor()?.with_requires_grad(true);
                b = b.detach().clone_tensor()?.with_requires_grad(true);
            }
            let ss = SparseSemiStructuredTensor::from_dense(&a, true)?;
            let out = semi_structured_mm(&ss, &b)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_a".into(),
                    json!(canon_tensor(&require_grad(&a, "a")?)?),
                );
                res.insert(
                    "grad_b".into(),
                    json!(canon_tensor(&require_grad(&b, "b")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_semi_structured_2_4 fn '{other}'"
        ))),
    }
}

/// Exact PyTorch `torch.can_cast(from, to)` category lattice:
/// complex cannot narrow to non-complex; float cannot narrow to int/bool; non-bool cannot narrow to bool.
const fn torch_can_cast(from: DType, to: DType) -> bool {
    if from.is_complex() && !to.is_complex() {
        return false;
    }
    if from.is_floating_point() && !to.is_floating_point() && !to.is_complex() {
        return false;
    }
    if !matches!(from, DType::Bool) && matches!(to, DType::Bool) {
        return false;
    }
    true
}

/// Exact PyTorch `torch.result_type(tensor_dtype, python_scalar)` promotion rule.
fn result_type_with_scalar(dt: DType, scalar: &Value) -> FireResult<DType> {
    if scalar.is_boolean() {
        Ok(dt)
    } else if scalar.is_i64() || scalar.is_u64() {
        if dt == DType::Bool {
            Ok(DType::I64)
        } else {
            Ok(dt)
        }
    } else if scalar.is_f64() {
        if dt.is_floating_point() || dt.is_complex() {
            Ok(dt)
        } else {
            Ok(DType::F32)
        }
    } else {
        Err(FireError::InvalidArgument(format!(
            "Unsupported scalar_b value: {scalar}"
        )))
    }
}

fn tril_flat_indices(n: usize, diag: isize) -> Vec<i64> {
    let mut indices = Vec::new();
    for i in 0..n {
        let i_s = i as isize;
        for j in 0..n {
            if (j as isize) <= i_s + diag {
                indices.push((i * n + j) as i64);
            }
        }
    }
    indices
}

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros()).div_ceil(2);
    let mut x = 1u128 << shift;
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

fn solve_tril_matrix_dim(vec_len: usize, diag: isize) -> FireResult<usize> {
    if diag <= 0 {
        let disc = 8u128
            .checked_mul(vec_len as u128)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| {
                FireError::InvalidArgument("vec_to_tril_matrix length overflow".into())
            })?;
        let s = isqrt_u128(disc);
        if s * s != disc || !(s - 1).is_multiple_of(2) {
            return Err(FireError::InvalidArgument(format!(
                "vec_to_tril_matrix: length {vec_len} is not a valid triangular length for diag={diag}"
            )));
        }
        let k = ((s - 1) / 2) as usize;
        let offset = (-diag) as usize;
        Ok(k + offset)
    } else {
        // Positive diag: find unique n >= 1 with count(j <= i + diag) == vec_len.
        let mut n = 1usize;
        loop {
            let count = tril_flat_indices(n, diag).len();
            if count == vec_len {
                return Ok(n);
            }
            if count > vec_len {
                return Err(FireError::InvalidArgument(format!(
                    "vec_to_tril_matrix: length {vec_len} is not a valid triangular length for diag={diag}"
                )));
            }
            n += 1;
        }
    }
}

/// 13. `w14_cross_aliases`
pub(super) fn eval_w14_cross_aliases(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;

    match fn_name {
        "can_cast" => {
            let dt_from = resolve_dtype(payload.get("from_dtype"))?;
            let dt_to = resolve_dtype(payload.get("to_dtype"))?;
            Ok(json!({
                "from_dtype": canon_dtype_name(dt_from),
                "to_dtype": canon_dtype_name(dt_to),
                "can_cast": torch_can_cast(dt_from, dt_to),
            }))
        }
        "result_type" => {
            let dt_a = resolve_dtype(payload.get("dtype_a"))?;
            let rt = if let Some(sb) = payload.get("scalar_b") {
                result_type_with_scalar(dt_a, sb)?
            } else {
                let dt_b = resolve_dtype(payload.get("dtype_b"))?;
                DType::promote(dt_a, dt_b)
            };
            Ok(json!({ "result_dtype": canon_dtype_name(rt) }))
        }
        "scalar_tensor" => {
            let val = req_field(payload, "value")?;
            let dt_val = payload
                .get("dtype")
                .filter(|v| !v.is_null())
                .cloned()
                .unwrap_or_else(|| Value::String("float32".into()));
            let dt = resolve_dtype(Some(&dt_val))?;
            let out = if dt == DType::Bool {
                let b = if let Some(bv) = val.as_bool() {
                    bv
                } else if let Some(iv) = val.as_i64() {
                    iv != 0
                } else if let Some(fv) = val.as_f64() {
                    fv != 0.0
                } else {
                    return Err(FireError::InvalidArgument(
                        "scalar_tensor value must be bool or number".into(),
                    ));
                };
                Tensor::from_bool(&[b], &[], device)?
            } else {
                let f = if let Some(fv) = val.as_f64() {
                    fv
                } else if let Some(bv) = val.as_bool() {
                    if bv {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    return Err(FireError::InvalidArgument(
                        "scalar_tensor value must be numeric".into(),
                    ));
                };
                Tensor::full_with_dtype(&[], f, dt, device)?
            };
            let vals: Vec<Value> = if dt == DType::Bool {
                vec![Value::Bool(out.to_bool_vec()?[0])]
            } else if !dt.is_floating_point() && !dt.is_complex() {
                vec![Value::from(to_i64_vec(&out)?[0])]
            } else {
                vec![Value::from(canon_f64(extract_f64_vec(&out)?[0])?)]
            };
            Ok(json!({
                "shape": out.dims(),
                "ndim": out.rank(),
                "dtype": canon_dtype_name(dt),
                "values": vals,
            }))
        }
        "frobenius_norm" => {
            let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let dims: Vec<isize> = match payload.get("dim") {
                Some(v) if !v.is_null() => {
                    let raw = parse_i64_list(v, "dim")?;
                    let mut ds = Vec::with_capacity(raw.len());
                    for d in raw {
                        ds.push(validate_dim(d as isize, x.rank())? as isize);
                    }
                    ds
                }
                _ => (0..x.rank()).map(|d| d as isize).collect(),
            };
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = x.vector_norm(2.0, &dims, keepdim)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor(&require_grad(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "nuclear_norm" => {
            let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
            if x.rank() < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "nuclear_norm requires ndim >= 2, got {}",
                    x.rank()
                )));
            }
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let dims = match payload.get("dim") {
                Some(v) if !v.is_null() => {
                    let raw = parse_i64_list(v, "dim")?;
                    if raw.len() != 2 {
                        return Err(FireError::InvalidArgument(
                            "nuclear_norm dim must have length 2".into(),
                        ));
                    }
                    let d0 = validate_dim(raw[0] as isize, x.rank())? as isize;
                    let d1 = validate_dim(raw[1] as isize, x.rank())? as isize;
                    (d0, d1)
                }
                _ => (-2isize, -1isize),
            };
            let out = matrix_norm(&x, MatrixNormOrd::Nuc, dims, keepdim)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor(&require_grad(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "chain_matmul" => {
            let raw_mats = payload
                .get("matrices")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    FireError::InvalidArgument(
                        "chain_matmul requires non-empty matrices list".into(),
                    )
                })?;
            if raw_mats.is_empty() {
                return Err(FireError::InvalidArgument(
                    "chain_matmul requires non-empty matrices list".into(),
                ));
            }
            let mut mats = Vec::with_capacity(raw_mats.len());
            for m_spec in raw_mats {
                let mut m = make_w14_tensor(m_spec, device)?;
                if bwd {
                    m = m.detach().clone_tensor()?.with_requires_grad(true);
                }
                mats.push(m);
            }
            let out = if mats.len() == 1 {
                mats[0].clone()
            } else {
                let refs: Vec<&Tensor> = mats.iter().collect();
                linalg_multi_dot(&refs)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                let mut grads = Vec::with_capacity(mats.len());
                for (i, m) in mats.iter().enumerate() {
                    grads.push(canon_tensor(&require_grad(m, &format!("matrices[{i}]"))?)?);
                }
                res.insert("grads".into(), json!(grads));
            }
            Ok(Value::Object(res))
        }
        "dist" => {
            let mut a = make_w14_tensor(req_field(payload, "a")?, device)?;
            let mut b = make_w14_tensor(req_field(payload, "b")?, device)?;
            let p = opt_f64(payload, "p", 2.0)?;
            if bwd {
                a = a.detach().clone_tensor()?.with_requires_grad(true);
                b = b.detach().clone_tensor()?.with_requires_grad(true);
            }
            let diff = a.sub(&b)?;
            let out = diff.vector_norm(p, &[], false)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                out.backward()?;
                res.insert(
                    "grad_a".into(),
                    json!(canon_tensor(&require_grad(&a, "a")?)?),
                );
                res.insert(
                    "grad_b".into(),
                    json!(canon_tensor(&require_grad(&b, "b")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "adjoint" => {
            let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
            if x.rank() < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "adjoint requires ndim >= 2, got {}",
                    x.rank()
                )));
            }
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = if x.dtype().is_complex() {
                x.conj()?.transpose(-2, -1)?
            } else {
                x.transpose(-2, -1)?
            };
            if out.dtype().is_complex() {
                let (re, im) = canon_complex(&out)?;
                let mut res = Map::new();
                res.insert("shape".into(), json!(out.dims()));
                res.insert("dtype".into(), json!(canon_dtype_name(out.dtype())));
                res.insert("real".into(), json!(re));
                res.insert("imag".into(), json!(im));
                if bwd {
                    complex_weighted_loss(&out)?.backward()?;
                    let gx = require_grad(&x, "x")?;
                    let (gre, gim) = canon_complex(&gx)?;
                    res.insert("grad_x_real".into(), json!(gre));
                    res.insert("grad_x_imag".into(), json!(gim));
                }
                return Ok(Value::Object(res));
            }
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor(&require_grad(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "conj_physical" => {
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            if x.dtype().is_complex() {
                let out = x.conj()?.clone_tensor()?;
                let (re, im) = canon_complex(&out)?;
                return Ok(json!({
                    "shape": out.dims(),
                    "dtype": canon_dtype_name(out.dtype()),
                    "real": re,
                    "imag": im,
                }));
            }
            let out = x.clone_tensor()?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "gumbel_softmax" => {
            let logits = make_w14_tensor(req_field(payload, "logits")?, device)?;
            let tau = opt_f64(payload, "tau", 1.0)?;
            let hard = opt_bool(payload, "hard", true)?;
            let dim = validate_dim(opt_isize(payload, "dim", -1)?, logits.rank())? as isize;
            if !tau.is_finite() || tau <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "gumbel_softmax requires tau > 0, got {tau}"
                )));
            }
            let seed = opt_i64(payload, "seed", 0)? as u64;
            let mut rng = Generator::new(seed);
            let out = gumbel_softmax(&logits, tau, hard, dim, &mut rng)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "tril_matrix_to_vec" => {
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let rank = x.rank();
            if rank < 2 || x.dims()[rank - 1] != x.dims()[rank - 2] {
                return Err(FireError::ShapeMismatch(format!(
                    "tril_matrix_to_vec requires square [..., N, N], got {}",
                    x.shape()
                )));
            }
            let diag = opt_isize(payload, "diag", 0)?;
            let n = x.dims()[rank - 1];
            let batch = &x.dims()[..rank - 2];
            let idx_1d = tril_flat_indices(n, diag);
            let m = idx_1d.len();
            let mut out_dims = Vec::with_capacity(batch.len() + 1);
            out_dims.extend_from_slice(batch);
            out_dims.push(m);
            let out = if m == 0 || x.numel() == 0 {
                Tensor::zeros(&out_dims, x.dtype(), device)?
            } else {
                let mut flat_dims = Vec::with_capacity(batch.len() + 1);
                flat_dims.extend_from_slice(batch);
                flat_dims.push(n * n);
                let flat = x.reshape(&flat_dims)?;
                let mut idx_view = vec![1usize; batch.len()];
                idx_view.push(m);
                let idx_exp = Tensor::from_i64(&idx_1d, &idx_view, device)?.expand(&out_dims)?;
                flat.gather(-1, &idx_exp)?
            };
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "vec_to_tril_matrix" => {
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let rank = x.rank();
            if rank < 1 {
                return Err(FireError::ShapeMismatch(
                    "vec_to_tril_matrix requires ndim >= 1".into(),
                ));
            }
            let diag = opt_isize(payload, "diag", 0)?;
            let vec_len = x.dims()[rank - 1];
            let n = solve_tril_matrix_dim(vec_len, diag)?;
            let batch = &x.dims()[..rank - 1];
            let mut mat_dims = Vec::with_capacity(batch.len() + 2);
            mat_dims.extend_from_slice(batch);
            mat_dims.extend_from_slice(&[n, n]);
            let idx_1d = tril_flat_indices(n, diag);
            let out = if idx_1d.is_empty() || x.numel() == 0 {
                Tensor::zeros(&mat_dims, x.dtype(), device)?
            } else {
                let mut idx_view = vec![1usize; batch.len()];
                idx_view.push(vec_len);
                let idx_exp = Tensor::from_i64(&idx_1d, &idx_view, device)?.expand(x.dims())?;
                let mut flat_dims = Vec::with_capacity(batch.len() + 1);
                flat_dims.extend_from_slice(batch);
                flat_dims.push(n * n);
                Tensor::zeros(&flat_dims, x.dtype(), device)?
                    .scatter_add(-1, &idx_exp, &x)?
                    .reshape(&mat_dims)?
            };
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_cross_aliases fn '{other}'"
        ))),
    }
}
