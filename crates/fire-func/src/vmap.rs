//! Composable vectorizing map: [`InDim`], [`BatchedTensor`], [`vmap`], nested [`vmap_batched`],
//! general [`vmap_tensor`], and per-sample gradient transform [`vmap_grad`].

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::jac_hessian::{grad_and_value, validate_argnums};

/// Dimension mapping specifier for `vmap`, mirroring PyTorch's `in_dims` (`None` or `int`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InDim {
    /// Broadcast this argument unbatched across the mapped axis.
    None,
    /// Map along the specified axis (negative indices supported).
    Dim(isize),
}

impl InDim {
    /// Converts this specifier into `Option<isize>`.
    #[inline]
    pub const fn to_option(self) -> Option<isize> {
        match self {
            Self::None => None,
            Self::Dim(d) => Some(d),
        }
    }
}

impl From<Option<isize>> for InDim {
    #[inline]
    fn from(value: Option<isize>) -> Self {
        match value {
            Some(d) => Self::Dim(d),
            None => Self::None,
        }
    }
}

impl From<InDim> for Option<isize> {
    #[inline]
    fn from(value: InDim) -> Self {
        value.to_option()
    }
}

/// Inserts `extra_ones` singleton dimensions immediately after `insert_pos`.
fn pad_ones_at(t: &Tensor, insert_pos: usize, extra_ones: usize) -> FireResult<Tensor> {
    if extra_ones == 0 {
        return Ok(t.clone());
    }
    let old = t.dims();
    let mut dims = Vec::with_capacity(old.len() + extra_ones);
    dims.extend_from_slice(&old[..insert_pos]);
    dims.resize(insert_pos + extra_ones, 1);
    dims.extend_from_slice(&old[insert_pos..]);
    t.reshape(&dims)
}

#[inline]
fn logical_to_raw_dim(logical_dim: usize, bdim: Option<usize>) -> usize {
    match bdim {
        Some(bd) if logical_dim >= bd => logical_dim + 1,
        _ => logical_dim,
    }
}

#[inline]
fn scalar_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

/// Vectorized tensor carrying an optional physical batch dimension `bdim` alongside its
/// underlying batched [`Tensor`].
///
/// Operations on `BatchedTensor` dispatch a single vectorized batched `Tensor` op (moving `bdim`
/// to axis `0` when needed) rather than looping per batch item.
#[derive(Debug, Clone)]
pub struct BatchedTensor {
    tensor: Tensor,
    bdim: Option<usize>,
}

impl BatchedTensor {
    /// Constructs a [`BatchedTensor`] with optional physical batch axis `bdim`.
    pub fn new(tensor: Tensor, bdim: Option<usize>) -> FireResult<Self> {
        if let Some(bd) = bdim {
            if bd >= tensor.rank() {
                return Err(FireError::InvalidArgument(format!(
                    "BatchedTensor bdim {bd} out of range for shape {}",
                    tensor.shape()
                )));
            }
        }
        Ok(Self { tensor, bdim })
    }

    /// Wraps an unbatched tensor (`bdim = None`) that broadcasts across the batch dimension.
    #[inline]
    pub fn unbatched(tensor: Tensor) -> Self {
        Self { tensor, bdim: None }
    }

    /// Underlying physical tensor (including the batch dimension if present).
    #[inline]
    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    /// Physical batch dimension index, or `None` if unbatched.
    #[inline]
    pub fn bdim(&self) -> Option<usize> {
        self.bdim
    }

    /// Consumes this wrapper and returns the underlying physical tensor.
    #[inline]
    pub fn into_tensor(self) -> Tensor {
        self.tensor
    }

    /// Batch size along `bdim`, if batched.
    #[inline]
    pub fn batch_size(&self) -> Option<usize> {
        self.bdim.map(|bd| self.tensor.dims()[bd])
    }

    /// Logical dimension sizes (physical shape with `bdim` removed).
    pub fn logical_dims(&self) -> Vec<usize> {
        let dims = self.tensor.dims();
        match self.bdim {
            Some(bd) => {
                let mut out = Vec::with_capacity(dims.len() - 1);
                out.extend_from_slice(&dims[..bd]);
                out.extend_from_slice(&dims[bd + 1..]);
                out
            }
            None => dims.to_vec(),
        }
    }

    /// Logical rank (excluding `bdim`).
    #[inline]
    pub fn logical_rank(&self) -> usize {
        self.tensor.rank() - usize::from(self.bdim.is_some())
    }

    /// Scalar data type.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.tensor.dtype()
    }

    /// Device on which the underlying tensor resides.
    #[inline]
    pub fn device(&self) -> Device {
        self.tensor.device()
    }

    fn resolve_logical_dim(&self, dim: isize) -> FireResult<usize> {
        Shape::new(&self.logical_dims()).resolve_dim(dim)
    }

    fn move_bdim_to_front(&self) -> FireResult<Tensor> {
        match self.bdim {
            Some(0) => Ok(self.tensor.clone()),
            Some(bd) => self.tensor.movedim(&[bd as isize], &[0]),
            None => Ok(self.tensor.clone()),
        }
    }

    fn align_binary_pair(&self, other: &Self) -> FireResult<(Tensor, Tensor, Option<usize>)> {
        match (self.bdim, other.bdim) {
            (None, None) => Ok((self.tensor.clone(), other.tensor.clone(), None)),
            (Some(_), Some(_)) => {
                let a = self.move_bdim_to_front()?;
                let b = other.move_bdim_to_front()?;
                if a.dims()[0] != b.dims()[0] {
                    return Err(FireError::ShapeMismatch(format!(
                        "BatchedTensor batch size mismatch: {} vs {}",
                        a.dims()[0],
                        b.dims()[0]
                    )));
                }
                let r_a = a.rank() - 1;
                let r_b = b.rank() - 1;
                let max_r = r_a.max(r_b);
                let a_pad = pad_ones_at(&a, 1, max_r - r_a)?;
                let b_pad = pad_ones_at(&b, 1, max_r - r_b)?;
                Ok((a_pad, b_pad, Some(0)))
            }
            (Some(_), None) => {
                let a = self.move_bdim_to_front()?;
                let r_a = a.rank() - 1;
                let r_b = other.tensor.rank();
                let max_r = r_a.max(r_b);
                let a_pad = pad_ones_at(&a, 1, max_r - r_a)?;
                let b_pad = pad_ones_at(&other.tensor, 0, 1 + (max_r - r_b))?;
                Ok((a_pad, b_pad, Some(0)))
            }
            (None, Some(_)) => {
                let b = other.move_bdim_to_front()?;
                let r_a = self.tensor.rank();
                let r_b = b.rank() - 1;
                let max_r = r_a.max(r_b);
                let a_pad = pad_ones_at(&self.tensor, 0, 1 + (max_r - r_a))?;
                let b_pad = pad_ones_at(&b, 1, max_r - r_b)?;
                Ok((a_pad, b_pad, Some(0)))
            }
        }
    }

    // ------------------------------------------------------------------------
    // Vectorized Binary & Linear Algebra Ops
    // ------------------------------------------------------------------------

    /// Vectorized broadcasted addition.
    pub fn add(&self, other: &Self) -> FireResult<Self> {
        let (a, b, bdim) = self.align_binary_pair(other)?;
        Ok(Self {
            tensor: a.add(&b)?,
            bdim,
        })
    }

    /// Vectorized broadcasted subtraction.
    pub fn sub(&self, other: &Self) -> FireResult<Self> {
        let (a, b, bdim) = self.align_binary_pair(other)?;
        Ok(Self {
            tensor: a.sub(&b)?,
            bdim,
        })
    }

    /// Vectorized broadcasted multiplication.
    pub fn mul(&self, other: &Self) -> FireResult<Self> {
        let (a, b, bdim) = self.align_binary_pair(other)?;
        Ok(Self {
            tensor: a.mul(&b)?,
            bdim,
        })
    }

    /// Vectorized broadcasted division.
    pub fn div(&self, other: &Self) -> FireResult<Self> {
        let (a, b, bdim) = self.align_binary_pair(other)?;
        Ok(Self {
            tensor: a.div(&b)?,
            bdim,
        })
    }

    /// Vectorized scalar addition.
    pub fn add_scalar(&self, scalar: f64) -> FireResult<Self> {
        let c = scalar_like(scalar, &self.tensor)?;
        Ok(Self {
            tensor: self.tensor.add(&c)?,
            bdim: self.bdim,
        })
    }

    /// Vectorized scalar multiplication.
    pub fn mul_scalar(&self, scalar: f64) -> FireResult<Self> {
        let c = scalar_like(scalar, &self.tensor)?;
        Ok(Self {
            tensor: self.tensor.mul(&c)?,
            bdim: self.bdim,
        })
    }

    /// Vectorized N-D broadcasting matrix multiplication dispatched as a single batched matmul.
    pub fn matmul(&self, other: &Self) -> FireResult<Self> {
        let r_a = self.logical_rank();
        let r_b = other.logical_rank();
        if r_a == 0 || r_b == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "BatchedTensor::matmul requires logical rank >= 1 for both operands, got {:?} and {:?}",
                self.logical_dims(),
                other.logical_dims()
            )));
        }
        if self.bdim.is_none() && other.bdim.is_none() {
            return Ok(Self {
                tensor: self.tensor.matmul(&other.tensor)?,
                bdim: None,
            });
        }

        let a_batched = self.bdim.is_some();
        let b_batched = other.bdim.is_some();
        let mut a = self.move_bdim_to_front()?;
        let mut b = other.move_bdim_to_front()?;
        if a_batched && b_batched && a.dims()[0] != b.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "BatchedTensor::matmul batch size mismatch: {} vs {}",
                a.dims()[0],
                b.dims()[0]
            )));
        }

        let a_1d = r_a == 1;
        let b_1d = r_b == 1;
        if a_1d {
            a = if a_batched {
                a.unsqueeze(1)?
            } else {
                a.unsqueeze(0)?
            };
        }
        if b_1d {
            b = if b_batched {
                b.unsqueeze(2)?
            } else {
                b.unsqueeze(1)?
            };
        }

        let r_a_eff = r_a.max(2);
        let r_b_eff = r_b.max(2);
        let max_r = r_a_eff.max(r_b_eff);

        a = if a_batched {
            pad_ones_at(&a, 1, max_r - r_a_eff)?
        } else {
            pad_ones_at(&a, 0, 1 + (max_r - r_a_eff))?
        };
        b = if b_batched {
            pad_ones_at(&b, 1, max_r - r_b_eff)?
        } else {
            pad_ones_at(&b, 0, 1 + (max_r - r_b_eff))?
        };

        let mut out = a.matmul(&b)?;
        if b_1d {
            out = out.squeeze_dim(-1)?;
        }
        if a_1d {
            out = if b_1d {
                out.squeeze_dim(-1)?
            } else {
                out.squeeze_dim(-2)?
            };
        }
        Ok(Self {
            tensor: out,
            bdim: Some(0),
        })
    }

    /// Vectorized linear projection `self @ weight^T + bias` supporting batched inputs,
    /// batched weights (ensembles), or both in a single batched matmul.
    pub fn linear(&self, weight: &Self, bias: Option<&Self>) -> FireResult<Self> {
        let w_dims = weight.logical_dims();
        if w_dims.len() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "BatchedTensor::linear expects logical 2D weight [out_f, in_f], got {w_dims:?}"
            )));
        }
        let x_dims = self.logical_dims();
        if x_dims.is_empty() || x_dims[x_dims.len() - 1] != w_dims[1] {
            return Err(FireError::ShapeMismatch(format!(
                "BatchedTensor::linear input logical shape {x_dims:?} incompatible with weight {w_dims:?}"
            )));
        }
        let wt = weight.t()?;
        let y = self.matmul(&wt)?;
        if let Some(b) = bias {
            let b_dims = b.logical_dims();
            if b_dims.len() != 1 || b_dims[0] != w_dims[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "BatchedTensor::linear bias expected logical shape [{}], got {b_dims:?}",
                    w_dims[0]
                )));
            }
            y.add(b)
        } else {
            Ok(y)
        }
    }

    // ------------------------------------------------------------------------
    // Vectorized Unary & Activation Ops
    // ------------------------------------------------------------------------

    /// Vectorized negation.
    pub fn neg(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.neg()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized sine.
    pub fn sin(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.sin()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized cosine.
    pub fn cos(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.cos()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized hyperbolic tangent.
    pub fn tanh(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.tanh()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized sigmoid.
    pub fn sigmoid(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.sigmoid()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized ReLU.
    pub fn relu(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.relu()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized SiLU.
    pub fn silu(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.silu()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized exact GELU.
    pub fn gelu(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.gelu()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized exponential.
    pub fn exp(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.exp()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized natural logarithm.
    pub fn log(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.log()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized elementwise square.
    pub fn square(&self) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.square()?,
            bdim: self.bdim,
        })
    }

    /// Vectorized scalar power.
    pub fn pow_scalar(&self, exp: f64) -> FireResult<Self> {
        Ok(Self {
            tensor: self.tensor.pow_scalar(exp)?,
            bdim: self.bdim,
        })
    }

    // ------------------------------------------------------------------------
    // Vectorized Reductions & Normalizations
    // ------------------------------------------------------------------------

    /// Vectorized sum along logical dimension `dim`.
    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        let ld = self.resolve_logical_dim(dim)?;
        let raw_d = logical_to_raw_dim(ld, self.bdim);
        let out = self.tensor.sum_dim(raw_d as isize, keepdim)?;
        let new_bdim = self
            .bdim
            .map(|bd| if !keepdim && raw_d < bd { bd - 1 } else { bd });
        Ok(Self {
            tensor: out,
            bdim: new_bdim,
        })
    }

    /// Vectorized mean along logical dimension `dim`.
    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        let ld = self.resolve_logical_dim(dim)?;
        let raw_d = logical_to_raw_dim(ld, self.bdim);
        let out = self.tensor.mean_dim(raw_d as isize, keepdim)?;
        let new_bdim = self
            .bdim
            .map(|bd| if !keepdim && raw_d < bd { bd - 1 } else { bd });
        Ok(Self {
            tensor: out,
            bdim: new_bdim,
        })
    }

    /// Vectorized reduction over all logical dimensions by summation.
    pub fn sum_all(&self) -> FireResult<Self> {
        match self.bdim {
            None => Ok(Self {
                tensor: self.tensor.sum_dims(&[], false)?,
                bdim: None,
            }),
            Some(_) => {
                let t = self.move_bdim_to_front()?;
                if t.rank() == 1 {
                    return Ok(Self {
                        tensor: t,
                        bdim: Some(0),
                    });
                }
                let axes: Vec<isize> = (1..t.rank()).map(|d| d as isize).collect();
                Ok(Self {
                    tensor: t.sum_dims(&axes, false)?,
                    bdim: Some(0),
                })
            }
        }
    }

    /// Vectorized reduction over all logical dimensions by arithmetic mean.
    pub fn mean_all(&self) -> FireResult<Self> {
        match self.bdim {
            None => Ok(Self {
                tensor: self.tensor.mean_dims(&[], false)?,
                bdim: None,
            }),
            Some(_) => {
                let t = self.move_bdim_to_front()?;
                if t.rank() == 1 {
                    return Ok(Self {
                        tensor: t,
                        bdim: Some(0),
                    });
                }
                let axes: Vec<isize> = (1..t.rank()).map(|d| d as isize).collect();
                Ok(Self {
                    tensor: t.mean_dims(&axes, false)?,
                    bdim: Some(0),
                })
            }
        }
    }

    /// Vectorized softmax along logical dimension `dim`.
    pub fn softmax(&self, dim: isize) -> FireResult<Self> {
        let ld = self.resolve_logical_dim(dim)?;
        let raw_d = logical_to_raw_dim(ld, self.bdim);
        Ok(Self {
            tensor: self.tensor.softmax(raw_d as isize)?,
            bdim: self.bdim,
        })
    }

    /// Vectorized log-softmax along logical dimension `dim`.
    pub fn log_softmax(&self, dim: isize) -> FireResult<Self> {
        let ld = self.resolve_logical_dim(dim)?;
        let raw_d = logical_to_raw_dim(ld, self.bdim);
        Ok(Self {
            tensor: self.tensor.log_softmax(raw_d as isize)?,
            bdim: self.bdim,
        })
    }

    /// Vectorized RMSNorm over the last logical dimension.
    pub fn rms_norm(&self, weight: &Self, eps: f32) -> FireResult<Self> {
        let x_dims = self.logical_dims();
        let w_dims = weight.logical_dims();
        if x_dims.is_empty() || w_dims.len() != 1 || x_dims[x_dims.len() - 1] != w_dims[0] {
            return Err(FireError::ShapeMismatch(format!(
                "BatchedTensor::rms_norm: weight logical shape {w_dims:?} incompatible with input {x_dims:?}"
            )));
        }
        let x_front = self.move_bdim_to_front()?;
        let x_bdim = self.bdim.map(|_| 0usize);
        if weight.bdim.is_none() {
            return Ok(Self {
                tensor: x_front.rms_norm(&weight.tensor, eps)?,
                bdim: x_bdim,
            });
        }
        let x_norm = Self {
            tensor: x_front.rms_norm_opt(None, eps)?,
            bdim: x_bdim,
        };
        x_norm.mul(weight)
    }

    /// Vectorized LayerNorm over the last logical dimension.
    pub fn layer_norm(&self, weight: &Self, bias: &Self, eps: f32) -> FireResult<Self> {
        let x_dims = self.logical_dims();
        let w_dims = weight.logical_dims();
        let b_dims = bias.logical_dims();
        if x_dims.is_empty()
            || w_dims.len() != 1
            || b_dims.len() != 1
            || x_dims[x_dims.len() - 1] != w_dims[0]
            || w_dims[0] != b_dims[0]
        {
            return Err(FireError::ShapeMismatch(format!(
                "BatchedTensor::layer_norm: weight {w_dims:?} / bias {b_dims:?} incompatible with input {x_dims:?}"
            )));
        }
        let x_front = self.move_bdim_to_front()?;
        let x_bdim = self.bdim.map(|_| 0usize);
        if weight.bdim.is_none() && bias.bdim.is_none() {
            return Ok(Self {
                tensor: x_front.layer_norm(&weight.tensor, &bias.tensor, eps)?,
                bdim: x_bdim,
            });
        }
        let d = w_dims[0];
        let ones = Tensor::ones(&[d], x_front.dtype(), x_front.device())?;
        let zeros = Tensor::zeros(&[d], x_front.dtype(), x_front.device())?;
        let x_hat = Self {
            tensor: x_front.layer_norm(&ones, &zeros, eps)?,
            bdim: x_bdim,
        };
        x_hat.mul(weight)?.add(bias)
    }

    // ------------------------------------------------------------------------
    // Vectorized Shape / View Ops
    // ------------------------------------------------------------------------

    /// Reshapes the logical dimensions to `logical_shape`, preserving the batch axis at dim `0`.
    pub fn reshape(&self, logical_shape: &[usize]) -> FireResult<Self> {
        match self.bdim {
            None => Ok(Self {
                tensor: self.tensor.reshape(logical_shape)?,
                bdim: None,
            }),
            Some(_) => {
                let t = self.move_bdim_to_front()?;
                let mut full = Vec::with_capacity(1 + logical_shape.len());
                full.push(t.dims()[0]);
                full.extend_from_slice(logical_shape);
                Ok(Self {
                    tensor: t.reshape(&full)?,
                    bdim: Some(0),
                })
            }
        }
    }

    /// Swaps logical dimensions `dim0` and `dim1`.
    pub fn transpose(&self, dim0: isize, dim1: isize) -> FireResult<Self> {
        if self.logical_rank() == 0 {
            let scalar = Shape::scalar();
            let _ = scalar.resolve_dim_or_scalar(dim0)?;
            let _ = scalar.resolve_dim_or_scalar(dim1)?;
            return Ok(self.clone());
        }
        let l0 = self.resolve_logical_dim(dim0)?;
        let l1 = self.resolve_logical_dim(dim1)?;
        let r0 = logical_to_raw_dim(l0, self.bdim);
        let r1 = logical_to_raw_dim(l1, self.bdim);
        Ok(Self {
            tensor: self.tensor.transpose(r0 as isize, r1 as isize)?,
            bdim: self.bdim,
        })
    }

    /// Logical 2D transpose shorthand (identity for logical rank <= 1).
    pub fn t(&self) -> FireResult<Self> {
        match self.logical_rank() {
            0 | 1 => Ok(self.clone()),
            2 => self.transpose(0, 1),
            r => Err(FireError::ShapeMismatch(format!(
                "BatchedTensor::t expects logical rank <= 2, got {r}"
            ))),
        }
    }

    /// Inserts a logical singleton dimension at `dim`.
    pub fn unsqueeze(&self, dim: isize) -> FireResult<Self> {
        let ld = Shape::new(&self.logical_dims()).resolve_insertion_dim(dim)?;
        match self.bdim {
            None => Ok(Self {
                tensor: self.tensor.unsqueeze(ld as isize)?,
                bdim: None,
            }),
            Some(_) => {
                let t = self.move_bdim_to_front()?;
                Ok(Self {
                    tensor: t.unsqueeze((ld + 1) as isize)?,
                    bdim: Some(0),
                })
            }
        }
    }

    /// Squeezes logical dimension `dim` if its size is `1`.
    pub fn squeeze_dim(&self, dim: isize) -> FireResult<Self> {
        if self.logical_rank() == 0 {
            let _ = Shape::scalar().resolve_dim_or_scalar(dim)?;
            return Ok(self.clone());
        }
        let ld = self.resolve_logical_dim(dim)?;
        match self.bdim {
            None => Ok(Self {
                tensor: self.tensor.squeeze_dim(ld as isize)?,
                bdim: None,
            }),
            Some(_) => {
                let t = self.move_bdim_to_front()?;
                Ok(Self {
                    tensor: t.squeeze_dim((ld + 1) as isize)?,
                    bdim: Some(0),
                })
            }
        }
    }

    /// Narrows along logical dimension `dim`.
    pub fn narrow(&self, dim: isize, start: usize, length: usize) -> FireResult<Self> {
        let ld = self.resolve_logical_dim(dim)?;
        let raw_d = logical_to_raw_dim(ld, self.bdim);
        Ok(Self {
            tensor: self.tensor.narrow(raw_d as isize, start, length)?,
            bdim: self.bdim,
        })
    }

    /// Slices along logical dimension `dim`.
    pub fn slice(
        &self,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> FireResult<Self> {
        let ld = self.resolve_logical_dim(dim)?;
        let raw_d = logical_to_raw_dim(ld, self.bdim);
        Ok(Self {
            tensor: self.tensor.slice(raw_d as isize, start, end, step)?,
            bdim: self.bdim,
        })
    }

    /// Selects a single `index` along logical dimension `dim`.
    pub fn select(&self, dim: isize, index: isize) -> FireResult<Self> {
        let ld = self.resolve_logical_dim(dim)?;
        let raw_d = logical_to_raw_dim(ld, self.bdim);
        let out = self.tensor.select(raw_d as isize, index)?;
        let new_bdim = self.bdim.map(|bd| if raw_d < bd { bd - 1 } else { bd });
        Ok(Self {
            tensor: out,
            bdim: new_bdim,
        })
    }
}

fn validate_in_dims(
    in_dims: &[Option<isize>],
    inputs: &[Tensor],
    op: &str,
) -> FireResult<(Vec<Option<usize>>, usize)> {
    if in_dims.len() != inputs.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: in_dims length ({}) must match inputs length ({})",
            in_dims.len(),
            inputs.len()
        )));
    }
    let mut resolved = Vec::with_capacity(inputs.len());
    let mut batch_size: Option<usize> = None;
    for (i, (inp, &dim_opt)) in inputs.iter().zip(in_dims).enumerate() {
        match dim_opt {
            None => resolved.push(None),
            Some(d) => {
                let bd = inp.shape().resolve_dim(d)?;
                let b = inp.dims()[bd];
                if let Some(prev) = batch_size {
                    if prev != b {
                        return Err(FireError::ShapeMismatch(format!(
                            "{op}: inconsistent batch sizes across inputs (expected {prev}, input[{i}] dim {bd} has size {b})"
                        )));
                    }
                } else {
                    batch_size = Some(b);
                }
                resolved.push(Some(bd));
            }
        }
    }
    let Some(b) = batch_size else {
        return Err(FireError::InvalidArgument(format!(
            "{op}: at least one input must have a mapped batch dimension (in_dims cannot all be None)"
        )));
    };
    Ok((resolved, b))
}

fn finalize_vmap_output(
    out: BatchedTensor,
    batch_size: usize,
    out_dim: isize,
) -> FireResult<Tensor> {
    match out.bdim {
        Some(bd) => {
            let logical = Shape::new(&out.logical_dims());
            let target = logical.resolve_insertion_dim(out_dim)?;
            if bd == target {
                Ok(out.tensor)
            } else {
                out.tensor.movedim(&[bd as isize], &[target as isize])
            }
        }
        None => {
            let target = out.tensor.shape().resolve_insertion_dim(out_dim)?;
            let unsqueezed = out.tensor.unsqueeze(target as isize)?;
            let mut expanded_dims = unsqueezed.dims().to_vec();
            expanded_dims[target] = batch_size;
            unsqueezed.expand(&expanded_dims)?.contiguous()
        }
    }
}

/// Vectorizing map over batched [`Tensor`] inputs using true vectorized [`BatchedTensor`]
/// dispatch rules (single batched kernel per op, not an unvectorized loop), matching `torch.func.vmap`.
pub fn vmap<F>(
    f: F,
    in_dims: &[Option<isize>],
    out_dim: isize,
    inputs: &[Tensor],
) -> FireResult<Tensor>
where
    F: Fn(&[BatchedTensor]) -> FireResult<BatchedTensor>,
{
    let (resolved, batch_size) = validate_in_dims(in_dims, inputs, "vmap")?;
    let mut batched = Vec::with_capacity(inputs.len());
    for (inp, bd) in inputs.iter().zip(resolved) {
        batched.push(BatchedTensor::new(inp.clone(), bd)?);
    }
    let out = f(&batched)?;
    finalize_vmap_output(out, batch_size, out_dim)
}

/// Nested vectorized `vmap` operating directly on [`BatchedTensor`] arguments from an outer
/// [`vmap`], flattening `(B_outer, B_inner)` into a single vectorized batch of size
/// `B_outer * B_inner` and unflattening the result cleanly.
pub fn vmap_batched<F>(
    f: F,
    in_dims: &[Option<isize>],
    out_dim: isize,
    inputs: &[BatchedTensor],
) -> FireResult<BatchedTensor>
where
    F: Fn(&[BatchedTensor]) -> FireResult<BatchedTensor>,
{
    if in_dims.len() != inputs.len() {
        return Err(FireError::InvalidArgument(format!(
            "vmap_batched: in_dims length ({}) must match inputs length ({})",
            in_dims.len(),
            inputs.len()
        )));
    }

    let mut outer_b: Option<usize> = None;
    for (i, inp) in inputs.iter().enumerate() {
        if let Some(b) = inp.batch_size() {
            if let Some(prev) = outer_b {
                if prev != b {
                    return Err(FireError::ShapeMismatch(format!(
                        "vmap_batched: inconsistent outer batch sizes ({prev} vs input[{i}]={b})"
                    )));
                }
            } else {
                outer_b = Some(b);
            }
        }
    }

    // No outer batch axis active: delegate directly to single-level vectorized `vmap`.
    let Some(b1) = outer_b else {
        let raw_inputs: Vec<Tensor> = inputs.iter().map(|bt| bt.tensor.clone()).collect();
        let res = vmap(f, in_dims, out_dim, &raw_inputs)?;
        return Ok(BatchedTensor::unbatched(res));
    };

    let mut inner_b: Option<usize> = None;
    let mut resolved_inner: Vec<Option<usize>> = Vec::with_capacity(inputs.len());
    for (i, (inp, &dim_opt)) in inputs.iter().zip(in_dims).enumerate() {
        match dim_opt {
            None => resolved_inner.push(None),
            Some(d) => {
                let logical_dims = inp.logical_dims();
                let ld = Shape::new(&logical_dims).resolve_dim(d)?;
                let b2 = logical_dims[ld];
                if let Some(prev) = inner_b {
                    if prev != b2 {
                        return Err(FireError::ShapeMismatch(format!(
                            "vmap_batched: inconsistent inner batch sizes ({prev} vs input[{i}]={b2})"
                        )));
                    }
                } else {
                    inner_b = Some(b2);
                }
                resolved_inner.push(Some(ld));
            }
        }
    }
    let Some(b2) = inner_b else {
        return Err(FireError::InvalidArgument(
            "vmap_batched: at least one input must have a mapped inner batch dimension".into(),
        ));
    };

    let b12 = b1.checked_mul(b2).ok_or_else(|| {
        FireError::InvalidArgument(format!("vmap_batched: batch size overflow ({b1} * {b2})"))
    })?;

    let mut combined = Vec::with_capacity(inputs.len());
    for (inp, inner_ld) in inputs.iter().zip(resolved_inner) {
        match (inp.bdim, inner_ld) {
            (Some(outer_d), Some(ld)) => {
                let inner_raw = logical_to_raw_dim(ld, Some(outer_d));
                let moved = inp
                    .tensor
                    .movedim(&[outer_d as isize, inner_raw as isize], &[0, 1])?;
                let mut flat_dims = Vec::with_capacity(moved.rank() - 1);
                flat_dims.push(b12);
                flat_dims.extend_from_slice(&moved.dims()[2..]);
                combined.push(BatchedTensor::new(moved.reshape(&flat_dims)?, Some(0))?);
            }
            (Some(_), None) => {
                let front = inp.move_bdim_to_front()?;
                let unsq = front.unsqueeze(1)?;
                let mut exp_dims = unsq.dims().to_vec();
                exp_dims[1] = b2;
                let expanded = unsq.expand(&exp_dims)?;
                let mut flat_dims = Vec::with_capacity(expanded.rank() - 1);
                flat_dims.push(b12);
                flat_dims.extend_from_slice(&expanded.dims()[2..]);
                combined.push(BatchedTensor::new(expanded.reshape(&flat_dims)?, Some(0))?);
            }
            (None, Some(ld)) => {
                let moved = if ld == 0 {
                    inp.tensor.clone()
                } else {
                    inp.tensor.movedim(&[ld as isize], &[0])?
                };
                let unsq = moved.unsqueeze(0)?;
                let mut exp_dims = unsq.dims().to_vec();
                exp_dims[0] = b1;
                let expanded = unsq.expand(&exp_dims)?;
                let mut flat_dims = Vec::with_capacity(expanded.rank() - 1);
                flat_dims.push(b12);
                flat_dims.extend_from_slice(&expanded.dims()[2..]);
                combined.push(BatchedTensor::new(expanded.reshape(&flat_dims)?, Some(0))?);
            }
            (None, None) => combined.push(BatchedTensor::unbatched(inp.tensor.clone())),
        }
    }

    let out = f(&combined)?;
    match out.bdim {
        Some(_) => {
            let front = out.move_bdim_to_front()?;
            let rest = &front.dims()[1..];
            let mut unflat = Vec::with_capacity(rest.len() + 2);
            unflat.push(b1);
            unflat.push(b2);
            unflat.extend_from_slice(rest);
            let reshaped = front.reshape(&unflat)?;
            let target_inner = Shape::new(rest).resolve_insertion_dim(out_dim)?;
            let positioned = if target_inner == 0 {
                reshaped
            } else {
                reshaped.movedim(&[1], &[(1 + target_inner) as isize])?
            };
            BatchedTensor::new(positioned, Some(0))
        }
        None => {
            let rest = out.tensor.dims();
            let target_inner = Shape::new(rest).resolve_insertion_dim(out_dim)?;
            let unsq = out.tensor.unsqueeze(0)?.unsqueeze(1)?;
            let mut exp_dims = unsq.dims().to_vec();
            exp_dims[0] = b1;
            exp_dims[1] = b2;
            let expanded = unsq.expand(&exp_dims)?.contiguous()?;
            let positioned = if target_inner == 0 {
                expanded
            } else {
                expanded.movedim(&[1], &[(1 + target_inner) as isize])?
            };
            BatchedTensor::new(positioned, Some(0))
        }
    }
}

/// General composable tensor-level `vmap` supporting arbitrary closures over [`Tensor`] slices
/// (including nested `vmap_tensor`, `functional_call`, `grad`, `jvp`, and `vjp`) while preserving
/// full reverse-mode autograd through zero-copy `select` and `stack`.
pub fn vmap_tensor<F>(
    f: F,
    in_dims: &[Option<isize>],
    out_dim: isize,
    inputs: &[Tensor],
) -> FireResult<Tensor>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    let (resolved, batch_size) = validate_in_dims(in_dims, inputs, "vmap_tensor")?;
    if batch_size == 0 {
        return Err(FireError::InvalidArgument(
            "vmap_tensor: batch size 0 is not supported; use BatchedTensor vmap for empty batches"
                .into(),
        ));
    }

    let mut slices: Vec<Option<Vec<Tensor>>> = Vec::with_capacity(inputs.len());
    for (inp, bd) in inputs.iter().zip(resolved) {
        match bd {
            Some(d) => slices.push(Some(inp.unbind(d as isize)?)),
            None => slices.push(None),
        }
    }

    let mut outputs = Vec::with_capacity(batch_size);
    let mut args = Vec::with_capacity(inputs.len());
    for b in 0..batch_size {
        args.clear();
        for (i, inp) in inputs.iter().enumerate() {
            if let Some(ref unbound) = slices[i] {
                args.push(unbound[b].clone());
            } else {
                args.push(inp.clone());
            }
        }
        outputs.push(f(&args)?);
    }

    let target = outputs[0].shape().resolve_insertion_dim(out_dim)?;
    let refs: Vec<&Tensor> = outputs.iter().collect();
    Tensor::stack(&refs, target as isize)
}

fn vmap_grad_impl<F>(
    f: F,
    argnums: &[usize],
    in_dims: &[Option<isize>],
    out_dim: isize,
    inputs: &[Tensor],
    need_values: bool,
) -> FireResult<(Vec<Tensor>, Vec<Tensor>)>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    validate_argnums(argnums, inputs.len())?;
    let (resolved, batch_size) = validate_in_dims(in_dims, inputs, "vmap_grad")?;
    if batch_size == 0 {
        return Err(FireError::InvalidArgument(
            "vmap_grad: batch size must be > 0".into(),
        ));
    }

    let mut slices: Vec<Option<Vec<Tensor>>> = Vec::with_capacity(inputs.len());
    for (inp, bd) in inputs.iter().zip(resolved) {
        match bd {
            Some(d) => slices.push(Some(inp.unbind(d as isize)?)),
            None => slices.push(None),
        }
    }

    let mut per_arg_grads: Vec<Vec<Tensor>> = (0..argnums.len())
        .map(|_| Vec::with_capacity(batch_size))
        .collect();
    let mut values = if need_values {
        Vec::with_capacity(batch_size)
    } else {
        Vec::new()
    };
    let mut args = Vec::with_capacity(inputs.len());

    for b in 0..batch_size {
        args.clear();
        for (i, inp) in inputs.iter().enumerate() {
            if let Some(ref unbound) = slices[i] {
                args.push(unbound[b].clone());
            } else {
                args.push(inp.clone());
            }
        }
        let (gs, val) = grad_and_value(&f, argnums, &args)?;
        for (k, g) in gs.into_iter().enumerate() {
            per_arg_grads[k].push(g);
        }
        if need_values {
            values.push(val);
        }
    }

    let mut stacked_grads = Vec::with_capacity(argnums.len());
    for g_list in &per_arg_grads {
        let target = g_list[0].shape().resolve_insertion_dim(out_dim)?;
        let refs: Vec<&Tensor> = g_list.iter().collect();
        stacked_grads.push(Tensor::stack(&refs, target as isize)?);
    }
    Ok((stacked_grads, values))
}

/// Computes exact per-sample gradients `vmap(grad(f, argnums), in_dims)(inputs)` without mutating
/// caller `.grad()` slots, matching `torch.func.vmap(torch.func.grad(...))`.
pub fn vmap_grad<F>(
    f: F,
    argnums: &[usize],
    in_dims: &[Option<isize>],
    out_dim: isize,
    inputs: &[Tensor],
) -> FireResult<Vec<Tensor>>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    let (grads, _vals) = vmap_grad_impl(f, argnums, in_dims, out_dim, inputs, false)?;
    Ok(grads)
}

/// Computes exact per-sample `(gradients, scalar_values)` matching
/// `torch.func.vmap(torch.func.grad_and_value(...))`.
///
/// Per-sample gradients are stacked along `out_dim`, while per-sample 0-D scalar values are
/// stacked along dim `0` (shape `[B]`).
pub fn vmap_grad_and_value<F>(
    f: F,
    argnums: &[usize],
    in_dims: &[Option<isize>],
    out_dim: isize,
    inputs: &[Tensor],
) -> FireResult<(Vec<Tensor>, Tensor)>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    let (grads, values) = vmap_grad_impl(f, argnums, in_dims, out_dim, inputs, true)?;
    let val_refs: Vec<&Tensor> = values.iter().collect();
    let stacked_vals = Tensor::stack(&val_refs, 0)?;
    Ok((grads, stacked_vals))
}
