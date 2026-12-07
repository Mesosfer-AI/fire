//! 1D/2D `DeviceMesh`, `Placement`, `DTensor`, differentiable autograd collectives,
//! Megatron-LM Tensor Parallelism (`ColwiseParallelLinear`, `RowwiseParallelLinear`), and
//! Sequence Parallelism (`SequenceParallelRMSNorm`, `SequenceParallelLayerNorm`).

use std::sync::Arc;

use fire_nn::Module;
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator, Shape};

use crate::collectives::{all_gather, all_reduce, reduce_scatter_tensor};
use crate::group::{DistReduceOp, ProcessGroup};
use crate::pipeline_ckpt::convert_module_tensor;

// ============================================================================
// Placement & DeviceMesh
// ============================================================================

/// Describes how a [`DTensor`] is distributed along a single mesh dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Placement {
    /// Tensor is evenly partitioned across the mesh dimension along tensor axis `dim`.
    Shard(usize),
    /// Tensor is identically replicated across every rank on the mesh dimension.
    Replicate,
    /// Tensor holds a pending partial reduction (`Sum`, `Avg`, `Min`, `Max`, `Product`)
    /// across the mesh dimension.
    Partial(DistReduceOp),
}

/// 1D or 2D logical topology of orthogonal [`ProcessGroup`]s (e.g. `[world_size]` or `[dp, tp]`).
#[derive(Debug, Clone)]
pub struct DeviceMesh {
    dim_groups: Vec<Arc<ProcessGroup>>,
    shape: Vec<usize>,
    coordinate: Vec<usize>,
    mesh_dim_names: Vec<String>,
    global_rank: usize,
}

impl DeviceMesh {
    /// Creates a 1D device mesh of shape `[pg.world_size()]`.
    pub fn new_1d(pg: Arc<ProcessGroup>) -> Self {
        let ws = pg.world_size();
        let rank = pg.rank();
        Self {
            dim_groups: vec![pg],
            shape: vec![ws],
            coordinate: vec![rank],
            mesh_dim_names: vec!["dim_0".to_string()],
            global_rank: rank,
        }
    }

    /// Creates a 2D device mesh of shape `[dp_pg.world_size(), tp_pg.world_size()]` with
    /// orthogonal data-parallel (`dim 0`) and tensor-parallel (`dim 1`) process groups.
    pub fn new_2d(
        dp_pg: Arc<ProcessGroup>,
        tp_pg: Arc<ProcessGroup>,
        mesh_dim_names: [&str; 2],
    ) -> Self {
        let dp = dp_pg.world_size();
        let tp = tp_pg.world_size();
        let dp_rank = dp_pg.rank();
        let tp_rank = tp_pg.rank();
        let global_rank = dp_rank * tp + tp_rank;
        Self {
            dim_groups: vec![dp_pg, tp_pg],
            shape: vec![dp, tp],
            coordinate: vec![dp_rank, tp_rank],
            mesh_dim_names: vec![mesh_dim_names[0].to_string(), mesh_dim_names[1].to_string()],
            global_rank,
        }
    }

    /// Initializes an in-process 2D `[dp, tp]` device mesh with orthogonal DP (column) and
    /// TP (row) sub-groups, returning all `dp * tp` rank meshes ordered by `dp_rank * tp + tp_rank`.
    pub fn init_inproc_2d(dp: usize, tp: usize) -> FireResult<Vec<DeviceMesh>> {
        if dp == 0 || tp == 0 {
            return Err(FireError::InvalidArgument(format!(
                "DeviceMesh::init_inproc_2d requires dp >= 1 and tp >= 1, got dp={dp}, tp={tp}"
            )));
        }
        let total = dp.checked_mul(tp).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "DeviceMesh::init_inproc_2d size overflow: {dp} * {tp}"
            ))
        })?;

        // Column sub-groups: ranks with identical `tp_rank` communicate along `dp`.
        let mut dp_cols = Vec::with_capacity(tp);
        for _ in 0..tp {
            dp_cols.push(ProcessGroup::init_inproc(dp)?);
        }
        // Row sub-groups: ranks with identical `dp_rank` communicate along `tp`.
        let mut tp_rows = Vec::with_capacity(dp);
        for _ in 0..dp {
            tp_rows.push(ProcessGroup::init_inproc(tp)?);
        }

        let mut meshes = Vec::with_capacity(total);
        for (d, tp_row) in tp_rows.iter().enumerate() {
            for (t, tp_pg) in tp_row.iter().enumerate() {
                meshes.push(Self::new_2d(
                    Arc::clone(&dp_cols[t][d]),
                    Arc::clone(tp_pg),
                    ["dp", "tp"],
                ));
            }
        }
        Ok(meshes)
    }

    /// Initializes a real OS TCP 2D `[dp, tp]` device mesh using ephemeral local ports with
    /// orthogonal DP (column) and TP (row) sub-groups.
    pub fn init_tcp_2d(dp: usize, tp: usize) -> FireResult<Vec<DeviceMesh>> {
        if dp == 0 || tp == 0 {
            return Err(FireError::InvalidArgument(format!(
                "DeviceMesh::init_tcp_2d requires dp >= 1 and tp >= 1, got dp={dp}, tp={tp}"
            )));
        }
        let total = dp.checked_mul(tp).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "DeviceMesh::init_tcp_2d size overflow: {dp} * {tp}"
            ))
        })?;

        let mut dp_cols = Vec::with_capacity(tp);
        for _ in 0..tp {
            dp_cols.push(ProcessGroup::init_tcp_ephemeral(dp)?);
        }
        let mut tp_rows = Vec::with_capacity(dp);
        for _ in 0..dp {
            tp_rows.push(ProcessGroup::init_tcp_ephemeral(tp)?);
        }

        let mut meshes = Vec::with_capacity(total);
        for (d, tp_row) in tp_rows.iter().enumerate() {
            for (t, tp_pg) in tp_row.iter().enumerate() {
                meshes.push(Self::new_2d(
                    Arc::clone(&dp_cols[t][d]),
                    Arc::clone(tp_pg),
                    ["dp", "tp"],
                ));
            }
        }
        Ok(meshes)
    }

    /// Number of mesh dimensions (`1` or `2`).
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Extent along each mesh dimension.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Total number of ranks across all mesh dimensions.
    #[inline]
    pub fn world_size(&self) -> usize {
        self.shape.iter().copied().product()
    }

    /// Returns the [`ProcessGroup`] backing mesh dimension `dim`.
    pub fn dim_group(&self, dim: usize) -> FireResult<&Arc<ProcessGroup>> {
        self.dim_groups.get(dim).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "DeviceMesh dim {dim} out of range for {}-D mesh",
                self.ndim()
            ))
        })
    }

    /// Coordinate of this rank within the mesh (`[r]` for 1D, `[dp_rank, tp_rank]` for 2D).
    #[inline]
    pub fn get_coordinate(&self) -> &[usize] {
        &self.coordinate
    }

    /// Flattened global rank of this process within the mesh.
    #[inline]
    pub fn rank(&self) -> usize {
        self.global_rank
    }

    /// Names of each mesh dimension.
    #[inline]
    pub fn mesh_dim_names(&self) -> &[String] {
        &self.mesh_dim_names
    }
}

// ============================================================================
// Low-level Arbitrary-Dim Collective Helpers (`InProc` & `Tcp`)
// ============================================================================

fn validate_axis(op: &str, rank: usize, dim: usize) -> FireResult<()> {
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dim {dim} out of range for tensor rank {rank}"
        )));
    }
    Ok(())
}

fn validate_divisible(op: &str, size: usize, world_size: usize, dim: usize) -> FireResult<()> {
    if !size.is_multiple_of(world_size) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} size ({size}) must be divisible by world_size ({world_size})"
        )));
    }
    Ok(())
}

/// All-gathers `x` across `pg` and concatenates along arbitrary axis `dim` under `no_grad`.
fn all_gather_along_dim(x: &Tensor, dim: usize, pg: &Arc<ProcessGroup>) -> FireResult<Tensor> {
    validate_axis("all_gather_along_dim", x.rank(), dim)?;
    let ws = pg.world_size();
    if ws == 1 {
        return no_grad(|| x.clone_tensor());
    }
    no_grad(|| {
        let mut outputs = Vec::with_capacity(ws);
        for _ in 0..ws {
            outputs.push(Tensor::zeros_like(x)?);
        }
        all_gather(pg, &outputs, x, false)?;
        let refs: Vec<&Tensor> = outputs.iter().collect();
        Tensor::cat(&refs, dim as isize)
    })
}

/// Reduces `x` across `pg` with `op` and scatters equal chunks along arbitrary axis `dim` under `no_grad`.
fn reduce_scatter_along_dim(
    x: &Tensor,
    dim: usize,
    op: DistReduceOp,
    pg: &Arc<ProcessGroup>,
) -> FireResult<Tensor> {
    validate_axis("reduce_scatter_along_dim", x.rank(), dim)?;
    let ws = pg.world_size();
    validate_divisible("reduce_scatter_along_dim", x.dims()[dim], ws, dim)?;
    if ws == 1 {
        return no_grad(|| x.clone_tensor());
    }
    no_grad(|| {
        if dim == 0 {
            let mut out_dims = x.dims().to_vec();
            out_dims[0] /= ws;
            let out = Tensor::zeros(&out_dims, x.dtype(), x.device())?;
            reduce_scatter_tensor(pg, &out, x, op, false)?;
            return Ok(out);
        }
        let transposed = x.transpose(0, dim as isize)?.contiguous()?;
        let mut out_t_dims = transposed.dims().to_vec();
        out_t_dims[0] /= ws;
        let out_t = Tensor::zeros(&out_t_dims, x.dtype(), x.device())?;
        reduce_scatter_tensor(pg, &out_t, &transposed, op, false)?;
        out_t.transpose(0, dim as isize)?.contiguous()
    })
}

/// Slices this rank's contiguous chunk along `dim` under `no_grad`.
fn slice_local_chunk(x: &Tensor, dim: usize, pg: &Arc<ProcessGroup>) -> FireResult<Tensor> {
    validate_axis("scatter_to_tp_region", x.rank(), dim)?;
    let ws = pg.world_size();
    validate_divisible("scatter_to_tp_region", x.dims()[dim], ws, dim)?;
    if ws == 1 {
        return no_grad(|| x.clone_tensor());
    }
    let chunk = x.dims()[dim] / ws;
    let start = pg.rank().checked_mul(chunk).ok_or_else(|| {
        FireError::InvalidArgument("scatter_to_tp_region slice offset overflow".into())
    })?;
    no_grad(|| x.narrow(dim as isize, start, chunk)?.clone_tensor())
}

// ============================================================================
// Differentiable Autograd Collectives (3 Adjoint Pairs)
// ============================================================================

/// Megatron `f` operator: forward = identity, backward = `all_reduce(Sum)`.
pub fn copy_to_tp_region(x: &Tensor, pg: Arc<ProcessGroup>) -> FireResult<Tensor> {
    if pg.world_size() == 1 {
        return Ok(x.clone());
    }
    let raw = x.detach();
    let pg_bwd = Arc::clone(&pg);
    apply_custom_function(
        std::slice::from_ref(x),
        raw,
        &[],
        move |_saved, grad_out| {
            let gx = reduce_from_tp_region(grad_out, Arc::clone(&pg_bwd))?;
            Ok(vec![Some(gx)])
        },
    )
}

/// Megatron `g` operator: forward = `all_reduce(Sum)`, backward = identity.
pub fn reduce_from_tp_region(x: &Tensor, pg: Arc<ProcessGroup>) -> FireResult<Tensor> {
    if pg.world_size() == 1 {
        return Ok(x.clone());
    }
    let raw = no_grad(|| x.clone_tensor())?;
    all_reduce(&pg, &raw, DistReduceOp::Sum, false)?;
    let pg_bwd = Arc::clone(&pg);
    apply_custom_function(
        std::slice::from_ref(x),
        raw,
        &[],
        move |_saved, grad_out| {
            let gx = copy_to_tp_region(grad_out, Arc::clone(&pg_bwd))?;
            Ok(vec![Some(gx)])
        },
    )
}

/// Differentiable gather from tensor-parallel region:
/// forward = `all_gather` concat along `dim`, backward = local chunk slice along `dim`.
pub fn gather_from_tp_region(x: &Tensor, dim: usize, pg: Arc<ProcessGroup>) -> FireResult<Tensor> {
    validate_axis("gather_from_tp_region", x.rank(), dim)?;
    if pg.world_size() == 1 {
        return Ok(x.clone());
    }
    let raw = all_gather_along_dim(x, dim, &pg)?;
    let pg_bwd = Arc::clone(&pg);
    apply_custom_function(
        std::slice::from_ref(x),
        raw,
        &[],
        move |_saved, grad_out| {
            let gx = scatter_to_tp_region(grad_out, dim, Arc::clone(&pg_bwd))?;
            Ok(vec![Some(gx)])
        },
    )
}

/// Differentiable scatter into tensor-parallel region:
/// forward = local chunk slice along `dim`, backward = `all_gather` concat along `dim`.
pub fn scatter_to_tp_region(x: &Tensor, dim: usize, pg: Arc<ProcessGroup>) -> FireResult<Tensor> {
    validate_axis("scatter_to_tp_region", x.rank(), dim)?;
    validate_divisible("scatter_to_tp_region", x.dims()[dim], pg.world_size(), dim)?;
    if pg.world_size() == 1 {
        return Ok(x.clone());
    }
    let raw = slice_local_chunk(x, dim, &pg)?;
    let pg_bwd = Arc::clone(&pg);
    apply_custom_function(
        std::slice::from_ref(x),
        raw,
        &[],
        move |_saved, grad_out| {
            let gx = gather_from_tp_region(grad_out, dim, Arc::clone(&pg_bwd))?;
            Ok(vec![Some(gx)])
        },
    )
}

/// Differentiable reduce-scatter for TP -> SP transitions:
/// forward = `reduce_scatter(Sum)` along `dim`, backward = `all_gather` along `dim`.
pub fn reduce_scatter_tp_region(
    x: &Tensor,
    dim: usize,
    pg: Arc<ProcessGroup>,
) -> FireResult<Tensor> {
    validate_axis("reduce_scatter_tp_region", x.rank(), dim)?;
    validate_divisible(
        "reduce_scatter_tp_region",
        x.dims()[dim],
        pg.world_size(),
        dim,
    )?;
    if pg.world_size() == 1 {
        return Ok(x.clone());
    }
    let raw = reduce_scatter_along_dim(x, dim, DistReduceOp::Sum, &pg)?;
    let pg_bwd = Arc::clone(&pg);
    apply_custom_function(
        std::slice::from_ref(x),
        raw,
        &[],
        move |_saved, grad_out| {
            let gx = all_gather_tp_region(grad_out, dim, Arc::clone(&pg_bwd))?;
            Ok(vec![Some(gx)])
        },
    )
}

/// Differentiable all-gather for SP -> TP transitions:
/// forward = `all_gather` along `dim`, backward = `reduce_scatter(Sum)` along `dim`.
pub fn all_gather_tp_region(x: &Tensor, dim: usize, pg: Arc<ProcessGroup>) -> FireResult<Tensor> {
    validate_axis("all_gather_tp_region", x.rank(), dim)?;
    if pg.world_size() == 1 {
        return Ok(x.clone());
    }
    let raw = all_gather_along_dim(x, dim, &pg)?;
    let pg_bwd = Arc::clone(&pg);
    apply_custom_function(
        std::slice::from_ref(x),
        raw,
        &[],
        move |_saved, grad_out| {
            let gx = reduce_scatter_tp_region(grad_out, dim, Arc::clone(&pg_bwd))?;
            Ok(vec![Some(gx)])
        },
    )
}

// ============================================================================
// DTensor
// ============================================================================

/// Distributed tensor associating a rank-local [`Tensor`] shard with its [`DeviceMesh`],
/// per-mesh-dimension [`Placement`] specification, and inferred global [`Shape`].
#[derive(Debug, Clone)]
pub struct DTensor {
    local_tensor: Tensor,
    mesh: DeviceMesh,
    placements: Vec<Placement>,
    global_shape: Shape,
}

impl DTensor {
    /// Wraps an already-sharded/replicated/partial rank-local tensor and infers its global shape.
    pub fn from_local(
        local_tensor: Tensor,
        mesh: DeviceMesh,
        placements: Vec<Placement>,
    ) -> FireResult<Self> {
        if placements.len() != mesh.ndim() {
            return Err(FireError::InvalidArgument(format!(
                "DTensor::from_local: placements len ({}) must match mesh ndim ({})",
                placements.len(),
                mesh.ndim()
            )));
        }
        let mut global_dims = local_tensor.dims().to_vec();
        for (m, &placement) in placements.iter().enumerate() {
            if let Placement::Shard(dim) = placement {
                validate_axis("DTensor::from_local", local_tensor.rank(), dim)?;
                global_dims[dim] =
                    global_dims[dim]
                        .checked_mul(mesh.shape()[m])
                        .ok_or_else(|| {
                            FireError::InvalidArgument(format!(
                                "DTensor::from_local: global dim {dim} overflowed usize"
                            ))
                        })?;
            }
        }
        let global_shape = Shape::try_new(&global_dims)?;
        Ok(Self {
            local_tensor,
            mesh,
            placements,
            global_shape,
        })
    }

    /// Distributes a global tensor across `mesh` according to `placements` (`Shard` or `Replicate`),
    /// validating axis bounds and divisibility along every `Shard(dim)` dimension.
    pub fn distribute_tensor(
        global_tensor: &Tensor,
        mesh: DeviceMesh,
        placements: Vec<Placement>,
    ) -> FireResult<Self> {
        if placements.len() != mesh.ndim() {
            return Err(FireError::InvalidArgument(format!(
                "DTensor::distribute_tensor: placements len ({}) must match mesh ndim ({})",
                placements.len(),
                mesh.ndim()
            )));
        }

        let global_shape = global_tensor.shape().clone();
        let mut cur = global_tensor.clone();
        for (m, &placement) in placements.iter().enumerate() {
            match placement {
                Placement::Replicate => {}
                Placement::Shard(dim) => {
                    validate_axis("DTensor::distribute_tensor", cur.rank(), dim)?;
                    let pg = mesh.dim_group(m)?;
                    validate_divisible(
                        "DTensor::distribute_tensor",
                        cur.dims()[dim],
                        pg.world_size(),
                        dim,
                    )?;
                    cur = scatter_to_tp_region(&cur, dim, Arc::clone(pg))?;
                }
                Placement::Partial(_) => {
                    return Err(FireError::InvalidArgument(
                        "DTensor::distribute_tensor only supports Shard and Replicate placements; use DTensor::from_local for Partial".into(),
                    ));
                }
            }
        }

        // Ensure an independent contiguous tensor when all placements were `Replicate`.
        if placements.iter().all(|p| *p == Placement::Replicate) {
            cur = cur.clone_tensor()?;
        }

        Ok(Self {
            local_tensor: cur,
            mesh,
            placements,
            global_shape,
        })
    }

    /// Redistributes this `DTensor` to `target_placements` across every mesh dimension.
    ///
    /// Executes unsharding/reducing transitions (`Shard -> Replicate`, `Partial -> Replicate`)
    /// before sharding transitions (`Replicate -> Shard`, `Partial -> Shard`) so cross-axis 2D
    /// re-sharding (e.g. `[Replicate, Shard(0)] -> [Shard(0), Replicate]`) succeeds cleanly.
    pub fn redistribute(&self, target_placements: &[Placement]) -> FireResult<Self> {
        if target_placements.len() != self.mesh.ndim() {
            return Err(FireError::InvalidArgument(format!(
                "DTensor::redistribute: target_placements len ({}) must match mesh ndim ({})",
                target_placements.len(),
                self.mesh.ndim()
            )));
        }
        for &dst in target_placements {
            if let Placement::Shard(dim) = dst {
                validate_axis("DTensor::redistribute", self.local_tensor.rank(), dim)?;
            }
        }

        let mut cur = self.local_tensor.clone();
        let mut cur_placements = self.placements.clone();

        // Pass 1: Grow/reduce dimensions transitioning to `Replicate` or changing shard/partial
        // axis in reverse mesh-dimension order (exact inverse of `0..ndim` scatter) so duplicate
        // `Shard(dim)` placements across 2D+ meshes unshard identically.
        for (m, &dst) in target_placements.iter().enumerate().rev() {
            let src = cur_placements[m];
            let must_unshard_inner = match src {
                Placement::Shard(d) => (0..m).any(|mo| {
                    cur_placements[mo] != target_placements[mo]
                        && (cur_placements[mo] == Placement::Shard(d)
                            || target_placements[mo] == Placement::Shard(d))
                }),
                _ => false,
            };
            if src == dst && !must_unshard_inner {
                continue;
            }
            let pg = self.mesh.dim_group(m)?;
            match (src, dst) {
                (Placement::Shard(src_dim), Placement::Replicate)
                | (Placement::Shard(src_dim), Placement::Shard(_))
                | (Placement::Shard(src_dim), Placement::Partial(_)) => {
                    cur = gather_from_tp_region(&cur, src_dim, Arc::clone(pg))?;
                    cur_placements[m] = Placement::Replicate;
                }
                (Placement::Partial(op), Placement::Replicate)
                | (Placement::Partial(op), Placement::Partial(_)) => {
                    cur = reduce_partial_to_replicate(&cur, op, pg)?;
                    cur_placements[m] = Placement::Replicate;
                }
                _ => {}
            }
        }

        // Pass 2: Apply remaining sharding and partial conversions.
        for (m, &dst) in target_placements.iter().enumerate() {
            let src = cur_placements[m];
            if src == dst {
                continue;
            }
            let pg = self.mesh.dim_group(m)?;
            match (src, dst) {
                (Placement::Replicate, Placement::Shard(dst_dim)) => {
                    cur = scatter_to_tp_region(&cur, dst_dim, Arc::clone(pg))?;
                    cur_placements[m] = Placement::Shard(dst_dim);
                }
                (Placement::Partial(op), Placement::Shard(dst_dim)) => {
                    cur = if op == DistReduceOp::Sum {
                        reduce_scatter_tp_region(&cur, dst_dim, Arc::clone(pg))?
                    } else {
                        reduce_scatter_along_dim(&cur, dst_dim, op, pg)?
                    };
                    cur_placements[m] = Placement::Shard(dst_dim);
                }
                (Placement::Replicate, Placement::Partial(op)) => {
                    cur = replicate_to_partial(&cur, op, pg)?;
                    cur_placements[m] = Placement::Partial(op);
                }
                _ => {}
            }
        }

        Self::from_local(cur, self.mesh.clone(), cur_placements)
    }

    /// Redistributes all mesh dimensions to [`Placement::Replicate`] and returns the full tensor.
    pub fn full_tensor(&self) -> FireResult<Tensor> {
        let targets = vec![Placement::Replicate; self.mesh.ndim()];
        Ok(self.redistribute(&targets)?.local_tensor)
    }

    /// Borrows this rank's local tensor shard.
    #[inline]
    pub fn to_local(&self) -> &Tensor {
        &self.local_tensor
    }

    /// Consumes this `DTensor` and returns its rank-local tensor shard.
    #[inline]
    pub fn into_local(self) -> Tensor {
        self.local_tensor
    }

    /// Logical global tensor shape across the full [`DeviceMesh`].
    #[inline]
    pub fn global_shape(&self) -> &Shape {
        &self.global_shape
    }

    /// Per-mesh-dimension placements.
    #[inline]
    pub fn placements(&self) -> &[Placement] {
        &self.placements
    }

    /// Backing [`DeviceMesh`].
    #[inline]
    pub fn mesh(&self) -> &DeviceMesh {
        &self.mesh
    }
}

fn reduce_partial_to_replicate(
    x: &Tensor,
    op: DistReduceOp,
    pg: &Arc<ProcessGroup>,
) -> FireResult<Tensor> {
    if op == DistReduceOp::Sum {
        return reduce_from_tp_region(x, Arc::clone(pg));
    }
    if pg.world_size() == 1 {
        return Ok(x.clone());
    }
    let raw = no_grad(|| x.clone_tensor())?;
    all_reduce(pg, &raw, op, false)?;
    if op == DistReduceOp::Avg && x.dtype().is_floating_point() {
        let ws = pg.world_size() as f64;
        return apply_custom_function(
            std::slice::from_ref(x),
            raw,
            &[],
            move |_saved, grad_out| {
                let scale =
                    Tensor::full_with_dtype(&[1], 1.0 / ws, grad_out.dtype(), grad_out.device())?;
                Ok(vec![Some(grad_out.mul(&scale)?)])
            },
        );
    }
    Ok(raw)
}

fn replicate_to_partial(
    x: &Tensor,
    op: DistReduceOp,
    pg: &Arc<ProcessGroup>,
) -> FireResult<Tensor> {
    if pg.world_size() == 1 {
        return Ok(x.clone());
    }
    match op {
        DistReduceOp::Sum => {
            if pg.rank() == 0 {
                Ok(x.clone())
            } else {
                Tensor::zeros_like(x)
            }
        }
        DistReduceOp::Avg | DistReduceOp::Min | DistReduceOp::Max => Ok(x.clone()),
        DistReduceOp::Product => {
            if pg.rank() == 0 {
                Ok(x.clone())
            } else {
                Tensor::ones_like(x)
            }
        }
    }
}

// ============================================================================
// Megatron-LM Tensor Parallel Linear Layers
// ============================================================================

/// All-gathers an optional gradient across `pg` along `dim` without deadlocking if only a subset
/// of ranks hold a gradient (`None` across all ranks returns `Ok(None)`).
fn all_gather_optional_grad(
    param: &Tensor,
    dim: usize,
    pg: &Arc<ProcessGroup>,
) -> FireResult<Option<Tensor>> {
    let ws = pg.world_size();
    let has_local = param.grad().is_some();
    let any_grad = if ws > 1 {
        let mask = Tensor::from_bytes(&[u8::from(has_local)], &[1], DType::U8, Device::Cpu)?;
        all_reduce(pg, &mask, DistReduceOp::Max, false)?;
        mask.to_bytes()?.first().copied().unwrap_or(0) != 0
    } else {
        has_local
    };
    if !any_grad {
        return Ok(None);
    }
    let g = match param.grad() {
        Some(g) => g,
        None => Tensor::zeros_like(param)?,
    };
    Ok(Some(all_gather_along_dim(&g, dim, pg)?))
}

fn linear_matmul_nd(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> FireResult<Tensor> {
    let wt = weight.t()?;
    if x.rank() == 2 {
        let y = x.matmul(&wt)?;
        return match bias {
            Some(b) => y.add(b),
            None => Ok(y),
        };
    }
    let in_features = weight.dims()[1];
    let out_features = weight.dims()[0];
    let leading = &x.dims()[..x.rank() - 1];
    let rows: usize = leading.iter().copied().product();
    let x2d = x.reshape(&[rows, in_features])?;
    let mut y2d = x2d.matmul(&wt)?;
    if let Some(b) = bias {
        y2d = y2d.add(b)?;
    }
    let mut out_dims = Vec::with_capacity(x.rank());
    out_dims.extend_from_slice(leading);
    out_dims.push(out_features);
    y2d.reshape(&out_dims)
}

/// Column-parallel linear layer (`Megatron-LM` `ColumnParallelLinear`).
///
/// Shards `weight [out_features, in_features]` along dim 0 into `[out_features / W, in_features]`
/// and optional `bias` into `[out_features / W]`. Forward wraps `x` in [`copy_to_tp_region`]
/// (`f` operator) so backward sums partial input gradients across all TP ranks, and optionally
/// gathers the output across the trailing dimension via [`gather_from_tp_region`].
#[derive(Debug, Clone)]
pub struct ColwiseParallelLinear {
    weight: Tensor,
    bias: Option<Tensor>,
    pg: Arc<ProcessGroup>,
    in_features: usize,
    out_features: usize,
    gather_output: bool,
}

impl ColwiseParallelLinear {
    /// Creates a new `ColwiseParallelLinear` with deterministic Kaiming-style normal weights
    /// (`out_features % world_size == 0`, else `FireError::InvalidArgument`).
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        seed: u64,
        device: Device,
        pg: Arc<ProcessGroup>,
        gather_output: bool,
    ) -> FireResult<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "ColwiseParallelLinear dimensions must be > 0, got in_features={in_features}, out_features={out_features}"
            )));
        }
        validate_divisible("ColwiseParallelLinear", out_features, pg.world_size(), 0)?;
        let out_local = out_features / pg.world_size();
        let rank = pg.rank();
        let weight = if device == Device::Meta {
            Tensor::zeros(&[out_local, in_features], DType::F32, Device::Meta)?
                .with_requires_grad(true)
        } else {
            let scale = 1.0 / (in_features as f32).sqrt();
            let mut rng = Generator::new(seed);
            let total = out_features.checked_mul(in_features).ok_or_else(|| {
                FireError::InvalidArgument("ColwiseParallelLinear weight size overflow".into())
            })?;
            let start = rank * out_local * in_features;
            let end = start + out_local * in_features;
            let mut local_vals = Vec::with_capacity(out_local * in_features);
            for i in 0..total {
                let v = rng.next_normal_f32() * scale;
                if i >= start && i < end {
                    local_vals.push(v);
                }
            }
            Tensor::from_f32(&local_vals, &[out_local, in_features], device)?
                .with_requires_grad(true)
        };
        let bias_tensor = if bias {
            Some(Tensor::zeros(&[out_local], DType::F32, device)?.with_requires_grad(true))
        } else {
            None
        };
        Ok(Self {
            weight,
            bias: bias_tensor,
            pg,
            in_features,
            out_features,
            gather_output,
        })
    }

    /// Shards full `weight [out_features, in_features]` (and optional `bias [out_features]`)
    /// across `pg` along dim 0, validating `out_features % world_size == 0`.
    pub fn from_full_tensors(
        weight: &Tensor,
        bias: Option<&Tensor>,
        pg: Arc<ProcessGroup>,
        gather_output: bool,
    ) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "ColwiseParallelLinear weight must be 2D [out_features, in_features], got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in_features = weight.dims()[1];
        if out_features == 0 || in_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "ColwiseParallelLinear weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        validate_divisible("ColwiseParallelLinear", out_features, pg.world_size(), 0)?;

        if let Some(b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "ColwiseParallelLinear bias expected shape [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "ColwiseParallelLinear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
            if b.dtype() != weight.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "ColwiseParallelLinear bias dtype {} differs from weight dtype {}",
                    b.dtype(),
                    weight.dtype()
                )));
            }
        }

        let ws = pg.world_size();
        let rank = pg.rank();
        let out_local = out_features / ws;
        let start = rank * out_local;

        let w_local = no_grad(|| weight.narrow(0, start, out_local)?.clone_tensor())?
            .with_requires_grad(weight.requires_grad());
        let b_local = match bias {
            Some(b) => Some(
                no_grad(|| b.narrow(0, start, out_local)?.clone_tensor())?
                    .with_requires_grad(b.requires_grad()),
            ),
            None => None,
        };

        Ok(Self {
            weight: w_local,
            bias: b_local,
            pg,
            in_features,
            out_features,
            gather_output,
        })
    }

    /// Constructs a `ColwiseParallelLinear` directly from already-sharded local tensors.
    pub fn from_local_tensors(
        weight: Tensor,
        bias: Option<Tensor>,
        pg: Arc<ProcessGroup>,
        gather_output: bool,
    ) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "ColwiseParallelLinear local weight must be 2D, got {}",
                weight.shape()
            )));
        }
        let out_local = weight.dims()[0];
        let in_features = weight.dims()[1];
        if out_local == 0 || in_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "ColwiseParallelLinear local weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_local {
                return Err(FireError::ShapeMismatch(format!(
                    "ColwiseParallelLinear local bias expected [{out_local}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "ColwiseParallelLinear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
        }
        let out_features = out_local.checked_mul(pg.world_size()).ok_or_else(|| {
            FireError::InvalidArgument("ColwiseParallelLinear out_features overflow".into())
        })?;
        Ok(Self {
            weight,
            bias,
            pg,
            in_features,
            out_features,
            gather_output,
        })
    }

    /// Runs `copy_to_tp_region(x)` -> local `x @ w_local^T + b_local` -> optional
    /// `gather_from_tp_region(..., last_dim)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "ColwiseParallelLinear expects rank >= 2 input [..., {}], got {}",
                self.in_features,
                x.shape()
            )));
        }
        if x.dims()[x.rank() - 1] != self.in_features {
            return Err(FireError::ShapeMismatch(format!(
                "ColwiseParallelLinear input trailing dim {} does not match in_features {}",
                x.dims()[x.rank() - 1],
                self.in_features
            )));
        }
        if x.device() != self.weight.device() {
            return Err(FireError::DeviceMismatch(format!(
                "ColwiseParallelLinear input on {} does not match weight on {}",
                x.device(),
                self.weight.device()
            )));
        }

        let x_in = copy_to_tp_region(x, Arc::clone(&self.pg))?;
        let y = linear_matmul_nd(&x_in, &self.weight, self.bias.as_ref())?;
        if self.gather_output {
            let last_dim = y.rank() - 1;
            gather_from_tp_region(&y, last_dim, Arc::clone(&self.pg))
        } else {
            Ok(y)
        }
    }

    /// Local weight shard `[out_features / world_size, in_features]`.
    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Local optional bias shard `[out_features / world_size]`.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Global input feature size.
    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Global output feature size across all TP ranks.
    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Rank-local output feature shard size (`out_features / world_size`).
    #[inline]
    pub fn local_out_features(&self) -> usize {
        self.weight.dims()[0]
    }

    /// Whether [`Self::forward`] all-gathers output across TP ranks.
    #[inline]
    pub fn gather_output(&self) -> bool {
        self.gather_output
    }

    /// Backing tensor-parallel [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }

    /// All-gathers the full `[out_features, in_features]` weight across TP ranks along dim 0.
    pub fn full_weight(&self) -> FireResult<Tensor> {
        all_gather_along_dim(&self.weight, 0, &self.pg)
    }

    /// All-gathers `weight.grad()` across TP ranks along dim 0 into `[out_features, in_features]`.
    pub fn full_grad_weight(&self) -> FireResult<Option<Tensor>> {
        all_gather_optional_grad(&self.weight, 0, &self.pg)
    }

    /// All-gathers `bias.grad()` across TP ranks along dim 0 into `[out_features]`.
    pub fn full_grad_bias(&self) -> FireResult<Option<Tensor>> {
        let Some(b) = &self.bias else {
            return Ok(None);
        };
        all_gather_optional_grad(b, 0, &self.pg)
    }
}

impl Module for ColwiseParallelLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ColwiseParallelLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight.clone()];
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight".to_string(), self.weight.clone())];
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let weight = convert_module_tensor(&self.weight, device, dtype, true)?;
        let bias = match &self.bias {
            Some(b) => Some(convert_module_tensor(b, device, dtype, true)?),
            None => None,
        };
        self.weight = weight;
        self.bias = bias;
        Ok(())
    }
}

/// Row-parallel linear layer (`Megatron-LM` `RowParallelLinear`).
///
/// Shards `weight [out_features, in_features]` along dim 1 into `[out_features, in_features / W]`
/// and keeps optional `bias [out_features]` replicated, adding `bias` ONCE AFTER
/// [`reduce_from_tp_region`] so it is never multiplied by `world_size`.
#[derive(Debug, Clone)]
pub struct RowwiseParallelLinear {
    weight: Tensor,
    bias: Option<Tensor>,
    pg: Arc<ProcessGroup>,
    in_features: usize,
    out_features: usize,
    input_is_parallel: bool,
}

impl RowwiseParallelLinear {
    /// Creates a new `RowwiseParallelLinear` with deterministic Kaiming-style normal weights
    /// (`in_features % world_size == 0`, else `FireError::InvalidArgument`).
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        seed: u64,
        device: Device,
        pg: Arc<ProcessGroup>,
        input_is_parallel: bool,
    ) -> FireResult<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "RowwiseParallelLinear dimensions must be > 0, got in_features={in_features}, out_features={out_features}"
            )));
        }
        validate_divisible("RowwiseParallelLinear", in_features, pg.world_size(), 1)?;
        let in_local = in_features / pg.world_size();
        let rank = pg.rank();
        let col_start = rank * in_local;
        let col_end = col_start + in_local;

        let weight = if device == Device::Meta {
            Tensor::zeros(&[out_features, in_local], DType::F32, Device::Meta)?
                .with_requires_grad(true)
        } else {
            let scale = 1.0 / (in_features as f32).sqrt();
            let mut rng = Generator::new(seed);
            let mut local_vals = Vec::with_capacity(out_features * in_local);
            for _row in 0..out_features {
                for col in 0..in_features {
                    let v = rng.next_normal_f32() * scale;
                    if col >= col_start && col < col_end {
                        local_vals.push(v);
                    }
                }
            }
            Tensor::from_f32(&local_vals, &[out_features, in_local], device)?
                .with_requires_grad(true)
        };
        let bias_tensor = if bias {
            Some(Tensor::zeros(&[out_features], DType::F32, device)?.with_requires_grad(true))
        } else {
            None
        };
        Ok(Self {
            weight,
            bias: bias_tensor,
            pg,
            in_features,
            out_features,
            input_is_parallel,
        })
    }

    /// Shards full `weight [out_features, in_features]` across `pg` along dim 1 (validating
    /// `in_features % world_size == 0`) and replicates optional `bias [out_features]`.
    pub fn from_full_tensors(
        weight: &Tensor,
        bias: Option<&Tensor>,
        pg: Arc<ProcessGroup>,
        input_is_parallel: bool,
    ) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "RowwiseParallelLinear weight must be 2D [out_features, in_features], got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in_features = weight.dims()[1];
        if out_features == 0 || in_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "RowwiseParallelLinear weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        validate_divisible("RowwiseParallelLinear", in_features, pg.world_size(), 1)?;

        if let Some(b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "RowwiseParallelLinear bias expected shape [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "RowwiseParallelLinear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
            if b.dtype() != weight.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "RowwiseParallelLinear bias dtype {} differs from weight dtype {}",
                    b.dtype(),
                    weight.dtype()
                )));
            }
        }

        let ws = pg.world_size();
        let rank = pg.rank();
        let in_local = in_features / ws;
        let start = rank * in_local;

        let w_local = no_grad(|| weight.narrow(1, start, in_local)?.clone_tensor())?
            .with_requires_grad(weight.requires_grad());
        let b_rep = match bias {
            Some(b) => Some(no_grad(|| b.clone_tensor())?.with_requires_grad(b.requires_grad())),
            None => None,
        };

        Ok(Self {
            weight: w_local,
            bias: b_rep,
            pg,
            in_features,
            out_features,
            input_is_parallel,
        })
    }

    /// Constructs a `RowwiseParallelLinear` directly from an already-sharded local weight and
    /// replicated optional bias.
    pub fn from_local_tensors(
        weight: Tensor,
        bias: Option<Tensor>,
        pg: Arc<ProcessGroup>,
        input_is_parallel: bool,
    ) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "RowwiseParallelLinear local weight must be 2D, got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in_local = weight.dims()[1];
        if out_features == 0 || in_local == 0 {
            return Err(FireError::InvalidArgument(format!(
                "RowwiseParallelLinear local weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "RowwiseParallelLinear bias expected [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "RowwiseParallelLinear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
        }
        let in_features = in_local.checked_mul(pg.world_size()).ok_or_else(|| {
            FireError::InvalidArgument("RowwiseParallelLinear in_features overflow".into())
        })?;
        Ok(Self {
            weight,
            bias,
            pg,
            in_features,
            out_features,
            input_is_parallel,
        })
    }

    /// Runs optional [`scatter_to_tp_region`] (when `input_is_parallel == false`) -> local partial
    /// matmul `x_local @ w_local^T` -> [`reduce_from_tp_region`] (`all_reduce(Sum)`) -> replicated
    /// `bias` addition (applied once after reduction).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "RowwiseParallelLinear expects rank >= 2 input, got {}",
                x.shape()
            )));
        }
        if x.device() != self.weight.device() {
            return Err(FireError::DeviceMismatch(format!(
                "RowwiseParallelLinear input on {} does not match weight on {}",
                x.device(),
                self.weight.device()
            )));
        }

        let x_local = if self.input_is_parallel {
            x.clone()
        } else {
            let last_dim = x.rank() - 1;
            if x.dims()[last_dim] != self.in_features {
                return Err(FireError::ShapeMismatch(format!(
                    "RowwiseParallelLinear input trailing dim {} does not match in_features {}",
                    x.dims()[last_dim],
                    self.in_features
                )));
            }
            scatter_to_tp_region(x, last_dim, Arc::clone(&self.pg))?
        };

        let expected_local_in = self.weight.dims()[1];
        if x_local.dims()[x_local.rank() - 1] != expected_local_in {
            return Err(FireError::ShapeMismatch(format!(
                "RowwiseParallelLinear local input trailing dim {} does not match local in_features {expected_local_in}",
                x_local.dims()[x_local.rank() - 1]
            )));
        }

        let partial = linear_matmul_nd(&x_local, &self.weight, None)?;
        let reduced = reduce_from_tp_region(&partial, Arc::clone(&self.pg))?;
        match &self.bias {
            Some(b) => reduced.add(b),
            None => Ok(reduced),
        }
    }

    /// Local weight shard `[out_features, in_features / world_size]`.
    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Replicated optional bias `[out_features]`.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Global input feature size across all TP ranks.
    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Rank-local input feature shard size (`in_features / world_size`).
    #[inline]
    pub fn local_in_features(&self) -> usize {
        self.weight.dims()[1]
    }

    /// Output feature size.
    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Whether [`Self::forward`] expects inputs already sharded along the last dimension.
    #[inline]
    pub fn input_is_parallel(&self) -> bool {
        self.input_is_parallel
    }

    /// Backing tensor-parallel [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }

    /// All-gathers the full `[out_features, in_features]` weight across TP ranks along dim 1.
    pub fn full_weight(&self) -> FireResult<Tensor> {
        all_gather_along_dim(&self.weight, 1, &self.pg)
    }

    /// All-gathers `weight.grad()` across TP ranks along dim 1 into `[out_features, in_features]`.
    pub fn full_grad_weight(&self) -> FireResult<Option<Tensor>> {
        all_gather_optional_grad(&self.weight, 1, &self.pg)
    }
}

impl Module for RowwiseParallelLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        RowwiseParallelLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight.clone()];
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight".to_string(), self.weight.clone())];
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let weight = convert_module_tensor(&self.weight, device, dtype, true)?;
        let bias = match &self.bias {
            Some(b) => Some(convert_module_tensor(b, device, dtype, true)?),
            None => None,
        };
        self.weight = weight;
        self.bias = bias;
        Ok(())
    }
}

// ============================================================================
// Sequence Parallel Normalization Layers
// ============================================================================

/// Sequence-Parallel RMSNorm operating on sequence-sharded activations `[B, T / W, D]`
/// with replicated `weight [D]`.
///
/// Wraps `weight` in [`copy_to_tp_region`] during [`Self::forward`] so `loss.backward()`
/// automatically all-reduces `weight.grad()` with [`DistReduceOp::Sum`] across all sequence
/// shards to match single-rank full-sequence gradients with zero manual sync calls.
#[derive(Debug, Clone)]
pub struct SequenceParallelRMSNorm {
    weight: Tensor,
    eps: f32,
    pg: Arc<ProcessGroup>,
}

impl SequenceParallelRMSNorm {
    /// Creates a `SequenceParallelRMSNorm` over trailing dimension `dim` with ones weight.
    pub fn new(dim: usize, eps: f32, device: Device, pg: Arc<ProcessGroup>) -> FireResult<Self> {
        if dim == 0 {
            return Err(FireError::InvalidArgument(
                "SequenceParallelRMSNorm dim must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SequenceParallelRMSNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let weight = Tensor::ones(&[dim], DType::F32, device)?.with_requires_grad(true);
        Ok(Self { weight, eps, pg })
    }

    /// Constructs a `SequenceParallelRMSNorm` from an existing replicated 1D `weight [D]`.
    pub fn from_weight(weight: Tensor, eps: f32, pg: Arc<ProcessGroup>) -> FireResult<Self> {
        if weight.rank() != 1 || weight.dims()[0] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "SequenceParallelRMSNorm weight must be non-empty 1D [D], got {}",
                weight.shape()
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SequenceParallelRMSNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        Ok(Self { weight, eps, pg })
    }

    /// Applies RMSNorm to sequence-sharded `x_shard [..., D]`, automatically summing `weight`
    /// gradients across all sequence-parallel ranks during `backward()`.
    pub fn forward(&self, x_shard: &Tensor) -> FireResult<Tensor> {
        if x_shard.rank() == 0 || x_shard.dims()[x_shard.rank() - 1] != self.weight.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "SequenceParallelRMSNorm expected trailing dim {}, got {}",
                self.weight.dims()[0],
                x_shard.shape()
            )));
        }
        let w_sync = copy_to_tp_region(&self.weight, Arc::clone(&self.pg))?;
        x_shard.rms_norm(&w_sync, self.eps)
    }

    /// Replicated `[D]` scale weight tensor.
    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Trailing feature dimension `D`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.weight.dims()[0]
    }

    /// Numerical stability epsilon.
    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Backing sequence-parallel [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }
}

impl Module for SequenceParallelRMSNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        SequenceParallelRMSNorm::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".to_string(), self.weight.clone())]
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_module_tensor(&self.weight, device, dtype, true)?;
        Ok(())
    }
}

/// Sequence-Parallel LayerNorm operating on sequence-sharded activations `[B, T / W, D]`
/// with replicated `weight [D]` and `bias [D]`.
///
/// Wraps both `weight` and `bias` in [`copy_to_tp_region`] during [`Self::forward`] so
/// `loss.backward()` automatically sums `grad_w` and `grad_b` across all sequence shards with
/// zero manual sync calls.
#[derive(Debug, Clone)]
pub struct SequenceParallelLayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f32,
    pg: Arc<ProcessGroup>,
}

impl SequenceParallelLayerNorm {
    /// Creates a `SequenceParallelLayerNorm` over trailing dimension `dim` with ones weight and
    /// zeros bias.
    pub fn new(dim: usize, eps: f32, device: Device, pg: Arc<ProcessGroup>) -> FireResult<Self> {
        if dim == 0 {
            return Err(FireError::InvalidArgument(
                "SequenceParallelLayerNorm dim must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SequenceParallelLayerNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let weight = Tensor::ones(&[dim], DType::F32, device)?.with_requires_grad(true);
        let bias = Tensor::zeros(&[dim], DType::F32, device)?.with_requires_grad(true);
        Ok(Self {
            weight,
            bias,
            eps,
            pg,
        })
    }

    /// Constructs a `SequenceParallelLayerNorm` from replicated 1D `weight [D]` and `bias [D]`.
    pub fn from_tensors(
        weight: Tensor,
        bias: Tensor,
        eps: f32,
        pg: Arc<ProcessGroup>,
    ) -> FireResult<Self> {
        if weight.rank() != 1 || bias.rank() != 1 || weight.dims()[0] != bias.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "SequenceParallelLayerNorm weight {} and bias {} must be matching 1D tensors",
                weight.shape(),
                bias.shape()
            )));
        }
        if weight.dims()[0] == 0 {
            return Err(FireError::InvalidArgument(
                "SequenceParallelLayerNorm dim must be > 0".into(),
            ));
        }
        if weight.device() != bias.device() {
            return Err(FireError::DeviceMismatch(format!(
                "SequenceParallelLayerNorm weight on {} differs from bias on {}",
                weight.device(),
                bias.device()
            )));
        }
        if weight.dtype() != bias.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "SequenceParallelLayerNorm weight dtype {} differs from bias dtype {}",
                weight.dtype(),
                bias.dtype()
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SequenceParallelLayerNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        Ok(Self {
            weight,
            bias,
            eps,
            pg,
        })
    }

    /// Applies LayerNorm to sequence-sharded `x_shard [..., D]`, automatically summing `weight`
    /// and `bias` gradients across all sequence-parallel ranks during `backward()`.
    pub fn forward(&self, x_shard: &Tensor) -> FireResult<Tensor> {
        if x_shard.rank() == 0 || x_shard.dims()[x_shard.rank() - 1] != self.weight.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "SequenceParallelLayerNorm expected trailing dim {}, got {}",
                self.weight.dims()[0],
                x_shard.shape()
            )));
        }
        let w_sync = copy_to_tp_region(&self.weight, Arc::clone(&self.pg))?;
        let b_sync = copy_to_tp_region(&self.bias, Arc::clone(&self.pg))?;
        x_shard.layer_norm(&w_sync, &b_sync, self.eps)
    }

    /// Replicated `[D]` scale weight tensor.
    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Replicated `[D]` shift bias tensor.
    #[inline]
    pub fn bias(&self) -> &Tensor {
        &self.bias
    }

    /// Trailing feature dimension `D`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.weight.dims()[0]
    }

    /// Numerical stability epsilon.
    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Backing sequence-parallel [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }
}

impl Module for SequenceParallelLayerNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        SequenceParallelLayerNorm::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("weight".to_string(), self.weight.clone()),
            ("bias".to_string(), self.bias.clone()),
        ]
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let weight = convert_module_tensor(&self.weight, device, dtype, true)?;
        let bias = convert_module_tensor(&self.bias, device, dtype, true)?;
        self.weight = weight;
        self.bias = bias;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use fire_tensor::Tensor;
    use fire_types::{Device, FireError, FireResult};

    use super::*;
    use crate::group::DistBackend;

    fn make_groups(backend: DistBackend, world_size: usize) -> FireResult<Vec<Arc<ProcessGroup>>> {
        match backend {
            DistBackend::InProc => ProcessGroup::init_inproc(world_size),
            DistBackend::Tcp => ProcessGroup::init_tcp_ephemeral(world_size),
        }
    }

    fn run_ranks<T, F>(groups: Vec<Arc<ProcessGroup>>, f: F) -> Vec<T>
    where
        T: Send + 'static,
        F: Fn(Arc<ProcessGroup>) -> T + Send + Sync + 'static,
    {
        let f = Arc::new(f);
        let handles: Vec<_> = groups
            .into_iter()
            .map(|pg| {
                let f = Arc::clone(&f);
                thread::spawn(move || f(pg))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread panicked"))
            .collect()
    }

    fn run_meshes<T, F>(meshes: Vec<DeviceMesh>, f: F) -> Vec<T>
    where
        T: Send + 'static,
        F: Fn(DeviceMesh) -> T + Send + Sync + 'static,
    {
        let f = Arc::new(f);
        let handles: Vec<_> = meshes
            .into_iter()
            .map(|mesh| {
                let f = Arc::clone(&f);
                thread::spawn(move || f(mesh))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("mesh thread panicked"))
            .collect()
    }

    fn deterministic_weight(shape: &[usize], device: Device) -> FireResult<Tensor> {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel)
            .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
            .collect();
        Tensor::from_f32(&vals, shape, device)
    }

    fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual={a}, expected={e}, diff={} (tol={tol})",
                (a - e).abs()
            );
        }
    }

    #[test]
    fn device_mesh_2d_orthogonal_groups_and_dtensor_redistribute_inproc_and_tcp() -> FireResult<()>
    {
        let global = Tensor::from_f32(
            &(0..24).map(|i| (i as f32) * 0.5 - 3.0).collect::<Vec<_>>(),
            &[4, 6],
            Device::Cpu,
        )?;
        let global_vals = global.to_f32_vec()?;

        for use_tcp in [false, true] {
            let meshes = if use_tcp {
                DeviceMesh::init_tcp_2d(2, 2)?
            } else {
                DeviceMesh::init_inproc_2d(2, 2)?
            };
            let g_ref = global.clone_tensor()?;

            let results = run_meshes(meshes, move |mesh| {
                assert_eq!(mesh.ndim(), 2);
                assert_eq!(mesh.shape(), &[2, 2]);
                assert_eq!(mesh.world_size(), 4);
                assert_eq!(mesh.mesh_dim_names(), &["dp", "tp"]);
                let coord = mesh.get_coordinate().to_vec();
                assert_eq!(mesh.rank(), coord[0] * 2 + coord[1]);
                assert!(matches!(
                    mesh.dim_group(2),
                    Err(FireError::InvalidArgument(_))
                ));

                // Verify orthogonality of DP (dim 0) and TP (dim 1) process groups.
                let dp_val =
                    Tensor::from_f32(&[(mesh.rank() + 1) as f32], &[1], Device::Cpu).unwrap();
                all_reduce(
                    mesh.dim_group(0).unwrap(),
                    &dp_val,
                    DistReduceOp::Sum,
                    false,
                )
                .unwrap();
                let tp_val =
                    Tensor::from_f32(&[(mesh.rank() + 1) as f32], &[1], Device::Cpu).unwrap();
                all_reduce(
                    mesh.dim_group(1).unwrap(),
                    &tp_val,
                    DistReduceOp::Sum,
                    false,
                )
                .unwrap();

                // 2D distribute [Shard(0), Shard(1)] -> local [2, 3], global [4, 6].
                let dt = DTensor::distribute_tensor(
                    &g_ref,
                    mesh.clone(),
                    vec![Placement::Shard(0), Placement::Shard(1)],
                )
                .unwrap();
                assert_eq!(dt.to_local().dims(), &[2, 3]);
                assert_eq!(dt.global_shape().dims(), &[4, 6]);
                assert_eq!(dt.placements(), &[Placement::Shard(0), Placement::Shard(1)]);

                // Cross-axis redistribute: [Shard(0), Shard(1)] -> [Shard(1), Shard(0)]
                let swapped = dt
                    .redistribute(&[Placement::Shard(1), Placement::Shard(0)])
                    .unwrap();
                assert_eq!(swapped.to_local().dims(), &[2, 3]);
                let full_swapped = swapped.full_tensor().unwrap().to_f32_vec().unwrap();

                // Tricky 2D axis swap where global dim 0 == 2 == dp == tp:
                // [Replicate, Shard(0)] -> [Shard(0), Replicate] requires Pass-1 unshard before Pass-2 shard.
                let small_g =
                    Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu).unwrap();
                let small_dt = DTensor::distribute_tensor(
                    &small_g,
                    mesh.clone(),
                    vec![Placement::Replicate, Placement::Shard(0)],
                )
                .unwrap();
                assert_eq!(small_dt.to_local().dims(), &[1, 2]);
                let small_moved = small_dt
                    .redistribute(&[Placement::Shard(0), Placement::Replicate])
                    .unwrap();
                assert_eq!(small_moved.to_local().dims(), &[1, 2]);
                let small_full = small_moved.full_tensor().unwrap().to_f32_vec().unwrap();

                (
                    coord,
                    dp_val.item_f32().unwrap(),
                    tp_val.item_f32().unwrap(),
                    full_swapped,
                    small_full,
                )
            });

            // Ranks layout: [[0, 1], [2, 3]] => values +1: [[1, 2], [3, 4]]
            // DP column sums: col0 = 1+3 = 4, col1 = 2+4 = 6
            // TP row sums: row0 = 1+2 = 3, row1 = 3+4 = 7
            let expected_dp = [4.0, 6.0, 4.0, 6.0];
            let expected_tp = [3.0, 3.0, 7.0, 7.0];
            for (r, (coord, dp_sum, tp_sum, full_swapped, small_full)) in results.iter().enumerate()
            {
                assert_eq!(coord, &[r / 2, r % 2]);
                assert!((dp_sum - expected_dp[r]).abs() < 1e-6);
                assert!((tp_sum - expected_tp[r]).abs() < 1e-6);
                assert_close("2d full_swapped", full_swapped, &global_vals, 1e-6);
                assert_close("2d small_full", small_full, &[1.0, 2.0, 3.0, 4.0], 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn dtensor_1d_partial_transitions_and_validation_errors() -> FireResult<()> {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2)?;
            let out = run_ranks(groups, |pg| {
                let r = pg.rank() as f32;
                let mesh = DeviceMesh::new_1d(pg);

                // Partial(Sum) -> Replicate and Partial(Sum) -> Shard(1)
                let local =
                    Tensor::from_f32(&[1.0 + r, 2.0 + r, 3.0 + r, 4.0 + r], &[2, 2], Device::Cpu)
                        .unwrap();
                let dt_partial = DTensor::from_local(
                    local,
                    mesh.clone(),
                    vec![Placement::Partial(DistReduceOp::Sum)],
                )
                .unwrap();
                let rep = dt_partial.redistribute(&[Placement::Replicate]).unwrap();
                let sharded = dt_partial.redistribute(&[Placement::Shard(1)]).unwrap();
                assert_eq!(sharded.to_local().dims(), &[2, 1]);
                let gathered = sharded.full_tensor().unwrap();

                // Validation errors: non-divisible Shard, Partial in distribute_tensor, bad placements len
                let odd = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu).unwrap();
                assert!(matches!(
                    DTensor::distribute_tensor(&odd, mesh.clone(), vec![Placement::Shard(1)]),
                    Err(FireError::InvalidArgument(_))
                ));
                assert!(matches!(
                    DTensor::distribute_tensor(
                        &odd,
                        mesh.clone(),
                        vec![Placement::Partial(DistReduceOp::Sum)]
                    ),
                    Err(FireError::InvalidArgument(_))
                ));
                assert!(matches!(
                    DTensor::from_local(
                        odd,
                        mesh,
                        vec![Placement::Replicate, Placement::Replicate]
                    ),
                    Err(FireError::InvalidArgument(_))
                ));

                (
                    rep.to_local().to_f32_vec().unwrap(),
                    sharded.to_local().to_f32_vec().unwrap(),
                    gathered.to_f32_vec().unwrap(),
                )
            });

            // Sum over r in {0, 1}: [1+2, 2+3, 3+4, 4+5] = [3, 5, 7, 9]
            for (r, (rep, sharded, gathered)) in out.iter().enumerate() {
                assert_close("partial->rep", rep, &[3.0, 5.0, 7.0, 9.0], 1e-6);
                assert_close(
                    "partial->shard->full",
                    gathered,
                    &[3.0, 5.0, 7.0, 9.0],
                    1e-6,
                );
                if r == 0 {
                    assert_close("partial->shard r0", sharded, &[3.0, 7.0], 1e-6);
                } else {
                    assert_close("partial->shard r1", sharded, &[5.0, 9.0], 1e-6);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn autograd_collectives_all_six_forward_and_backward_inproc_and_tcp() -> FireResult<()> {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2)?;
            let out = run_ranks(groups, |pg| {
                let r = pg.rank();
                let rf = r as f32;

                // 1. copy_to_tp_region: fwd=id, bwd=all_reduce(Sum)
                let x1 = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)
                    .unwrap()
                    .with_requires_grad(true);
                let y1 = copy_to_tp_region(&x1, Arc::clone(&pg)).unwrap();
                let scale1 = Tensor::from_f32(&[rf + 1.0, rf + 2.0], &[2], Device::Cpu).unwrap();
                y1.mul(&scale1)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap()
                    .backward()
                    .unwrap();
                let gx1 = x1.grad().unwrap().to_f32_vec().unwrap();

                // 2. reduce_from_tp_region: fwd=all_reduce(Sum), bwd=id
                let x2 = Tensor::from_f32(&[1.0 + rf, 3.0 + rf], &[2], Device::Cpu)
                    .unwrap()
                    .with_requires_grad(true);
                let y2 = reduce_from_tp_region(&x2, Arc::clone(&pg)).unwrap();
                let w2 = Tensor::from_f32(&[4.0, -5.0], &[2], Device::Cpu).unwrap();
                y2.mul(&w2)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap()
                    .backward()
                    .unwrap();
                let y2_v = y2.to_f32_vec().unwrap();
                let gx2 = x2.grad().unwrap().to_f32_vec().unwrap();

                // 3. gather_from_tp_region (fwd=all_gather, bwd=slice) & scatter_to_tp_region (fwd=slice, bwd=all_gather)
                let x3 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
                    .unwrap()
                    .with_requires_grad(true);
                let sc = scatter_to_tp_region(&x3, 1, Arc::clone(&pg)).unwrap();
                let ga = gather_from_tp_region(&sc, 1, Arc::clone(&pg)).unwrap();
                let w3 = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu).unwrap();
                ga.mul(&w3)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap()
                    .backward()
                    .unwrap();
                let ga_v = ga.to_f32_vec().unwrap();
                let gx3 = x3.grad().unwrap().to_f32_vec().unwrap();

                // 4. all_gather_tp_region (fwd=all_gather, bwd=reduce_scatter(Sum))
                let x4 = Tensor::from_f32(&[rf + 1.0, rf + 2.0], &[1, 2], Device::Cpu)
                    .unwrap()
                    .with_requires_grad(true);
                let ag = all_gather_tp_region(&x4, 1, Arc::clone(&pg)).unwrap(); // [1, 4]
                let w4 = Tensor::from_f32(
                    &[1.0 + rf, 2.0 + rf, 3.0 + rf, 4.0 + rf],
                    &[1, 4],
                    Device::Cpu,
                )
                .unwrap();
                ag.mul(&w4)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap()
                    .backward()
                    .unwrap();
                let gx4 = x4.grad().unwrap().to_f32_vec().unwrap();

                // 5. reduce_scatter_tp_region (fwd=reduce_scatter(Sum), bwd=all_gather)
                let x5 = Tensor::from_f32(
                    &[1.0 + rf, 2.0 + rf, 3.0 + rf, 4.0 + rf],
                    &[1, 4],
                    Device::Cpu,
                )
                .unwrap()
                .with_requires_grad(true);
                let rs = reduce_scatter_tp_region(&x5, 1, Arc::clone(&pg)).unwrap(); // [1, 2]
                let w5 =
                    Tensor::from_f32(&[rf * 10.0 + 1.0, rf * 10.0 + 2.0], &[1, 2], Device::Cpu)
                        .unwrap();
                rs.mul(&w5)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap()
                    .backward()
                    .unwrap();
                let rs_v = rs.to_f32_vec().unwrap();
                let gx5 = x5.grad().unwrap().to_f32_vec().unwrap();

                (gx1, y2_v, gx2, ga_v, gx3, gx4, rs_v, gx5)
            });

            for (r, (gx1, y2_v, gx2, ga_v, gx3, gx4, rs_v, gx5)) in out.iter().enumerate() {
                // sum_r [r+1, r+2] = [3, 5]
                assert_close("copy_to_tp gx", gx1, &[3.0, 5.0], 1e-6);
                assert_close("reduce_from_tp y", y2_v, &[3.0, 7.0], 1e-6);
                assert_close("reduce_from_tp gx", gx2, &[4.0, -5.0], 1e-6);
                assert_close("scatter->gather y", ga_v, &[1.0, 2.0, 3.0, 4.0], 1e-6);
                assert_close("scatter->gather gx", gx3, &[10.0, 20.0, 30.0, 40.0], 1e-6);
                // w4 sum across ranks = [3, 5, 7, 9] -> r0 gets [3, 5], r1 gets [7, 9]
                if r == 0 {
                    assert_close("all_gather_tp gx r0", gx4, &[3.0, 5.0], 1e-6);
                    assert_close("reduce_scatter_tp y r0", rs_v, &[3.0, 5.0], 1e-6);
                } else {
                    assert_close("all_gather_tp gx r1", gx4, &[7.0, 9.0], 1e-6);
                    assert_close("reduce_scatter_tp y r1", rs_v, &[7.0, 9.0], 1e-6);
                }
                // all_gather of w5: [1, 2, 11, 12]
                assert_close("reduce_scatter_tp gx", gx5, &[1.0, 2.0, 11.0, 12.0], 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn tp_mlp_colwise_gelu_rowwise_matches_single_rank_inproc_and_tcp() -> FireResult<()> {
        // Exact Megatron-LM TP MLP matching `adv_dtensor_tp_sp_ops` (`tp_mlp`):
        // ColwiseParallelLinear -> GeLU -> RowwiseParallelLinear on both 2D and 3D inputs.
        for x_shape in [vec![3usize, 4], vec![2usize, 3, 4]] {
            let x_init = Tensor::deterministic_sin(&x_shape, 730.0, 0.8, Device::Cpu)?;
            let w_col_init = Tensor::deterministic_sin(&[6, 4], 731.0, 0.5, Device::Cpu)?;
            let b_col_init = Tensor::deterministic_sin(&[6], 732.0, 0.2, Device::Cpu)?;
            let w_row_init = Tensor::deterministic_sin(&[4, 6], 733.0, 0.5, Device::Cpu)?;
            let b_row_init = Tensor::deterministic_sin(&[4], 734.0, 0.2, Device::Cpu)?;

            // Single-rank reference
            let x_ref = x_init.clone_tensor()?.with_requires_grad(true);
            let wc_ref = w_col_init.clone_tensor()?.with_requires_grad(true);
            let bc_ref = b_col_init.clone_tensor()?.with_requires_grad(true);
            let wr_ref = w_row_init.clone_tensor()?.with_requires_grad(true);
            let br_ref = b_row_init.clone_tensor()?.with_requires_grad(true);
            let h_ref = linear_matmul_nd(&x_ref, &wc_ref, Some(&bc_ref))?.gelu()?;
            let out_ref = linear_matmul_nd(&h_ref, &wr_ref, Some(&br_ref))?;
            let loss_w = deterministic_weight(out_ref.dims(), Device::Cpu)?;
            out_ref.mul(&loss_w)?.sum_dims(&[], false)?.backward()?;

            let ref_out = out_ref.to_f32_vec()?;
            let ref_gx = x_ref.grad().expect("ref_gx").to_f32_vec()?;
            let ref_gwc = wc_ref.grad().expect("ref_gwc").to_f32_vec()?;
            let ref_gbc = bc_ref.grad().expect("ref_gbc").to_f32_vec()?;
            let ref_gwr = wr_ref.grad().expect("ref_gwr").to_f32_vec()?;
            let ref_gbr = br_ref.grad().expect("ref_gbr").to_f32_vec()?;

            for backend in [DistBackend::InProc, DistBackend::Tcp] {
                let groups = make_groups(backend, 2)?;
                let x_c = x_init.clone_tensor()?;
                let wc_c = w_col_init.clone_tensor()?;
                let bc_c = b_col_init.clone_tensor()?;
                let wr_c = w_row_init.clone_tensor()?;
                let br_c = b_row_init.clone_tensor()?;
                let lw_c = loss_w.clone_tensor()?;

                let rank_out = run_ranks(groups, move |pg| {
                    let x = x_c.clone_tensor().unwrap().with_requires_grad(true);
                    let wc_full = wc_c.clone_tensor().unwrap().with_requires_grad(true);
                    let bc_full = bc_c.clone_tensor().unwrap().with_requires_grad(true);
                    let wr_full = wr_c.clone_tensor().unwrap().with_requires_grad(true);
                    let br_full = br_c.clone_tensor().unwrap().with_requires_grad(true);

                    let col = ColwiseParallelLinear::from_full_tensors(
                        &wc_full,
                        Some(&bc_full),
                        Arc::clone(&pg),
                        false,
                    )
                    .unwrap();
                    let row = RowwiseParallelLinear::from_full_tensors(
                        &wr_full,
                        Some(&br_full),
                        Arc::clone(&pg),
                        true,
                    )
                    .unwrap();

                    assert_eq!(col.weight().dims(), &[3, 4]);
                    assert_eq!(row.weight().dims(), &[4, 3]);

                    let h = col.forward(&x).unwrap().gelu().unwrap();
                    let out = row.forward(&h).unwrap();
                    out.mul(&lw_c)
                        .unwrap()
                        .sum_dims(&[], false)
                        .unwrap()
                        .backward()
                        .unwrap();

                    let gwc_full = col.full_grad_weight().unwrap().unwrap();
                    let gbc_full = col.full_grad_bias().unwrap().unwrap();
                    let gwr_full = row.full_grad_weight().unwrap().unwrap();
                    let gbr = row.bias().unwrap().grad().unwrap();

                    (
                        out.to_f32_vec().unwrap(),
                        x.grad().unwrap().to_f32_vec().unwrap(),
                        gwc_full.to_f32_vec().unwrap(),
                        gbc_full.to_f32_vec().unwrap(),
                        gwr_full.to_f32_vec().unwrap(),
                        gbr.to_f32_vec().unwrap(),
                    )
                });

                assert_eq!(rank_out[0], rank_out[1]);
                assert_close("tp_mlp out", &rank_out[0].0, &ref_out, 1e-5);
                assert_close("tp_mlp grad_x", &rank_out[0].1, &ref_gx, 1e-5);
                assert_close("tp_mlp grad_w_col", &rank_out[0].2, &ref_gwc, 1e-5);
                assert_close("tp_mlp grad_b_col", &rank_out[0].3, &ref_gbc, 1e-5);
                assert_close("tp_mlp grad_w_row", &rank_out[0].4, &ref_gwr, 1e-5);
                assert_close("tp_mlp grad_b_row", &rank_out[0].5, &ref_gbr, 1e-5);
            }
        }

        // Verify divisibility validation returns FireError::InvalidArgument.
        let pg2 = ProcessGroup::init_inproc(2)?.remove(0);
        let bad_col = Tensor::zeros(&[5, 4], DType::F32, Device::Cpu)?;
        assert!(matches!(
            ColwiseParallelLinear::from_full_tensors(&bad_col, None, Arc::clone(&pg2), false),
            Err(FireError::InvalidArgument(_))
        ));
        let bad_row = Tensor::zeros(&[4, 5], DType::F32, Device::Cpu)?;
        assert!(matches!(
            RowwiseParallelLinear::from_full_tensors(&bad_row, None, pg2, true),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn tp_standalone_colwise_gather_and_rowwise_scatter() -> FireResult<()> {
        let x_init = Tensor::deterministic_sin(&[2, 4], 740.0, 0.8, Device::Cpu)?;
        let w_init = Tensor::deterministic_sin(&[6, 4], 741.0, 0.5, Device::Cpu)?;
        let b_init = Tensor::deterministic_sin(&[6], 742.0, 0.2, Device::Cpu)?;

        // Standalone Colwise with gather_output = true
        let x_ref = x_init.clone_tensor()?.with_requires_grad(true);
        let w_ref = w_init.clone_tensor()?.with_requires_grad(true);
        let b_ref = b_init.clone_tensor()?.with_requires_grad(true);
        let out_ref = linear_matmul_nd(&x_ref, &w_ref, Some(&b_ref))?;
        let lw = deterministic_weight(out_ref.dims(), Device::Cpu)?;
        out_ref.mul(&lw)?.sum_dims(&[], false)?.backward()?;

        let groups = make_groups(DistBackend::InProc, 2)?;
        let x_c = x_init.clone_tensor()?;
        let w_c = w_init.clone_tensor()?;
        let b_c = b_init.clone_tensor()?;
        let lw_c = lw.clone_tensor()?;
        let col_res = run_ranks(groups, move |pg| {
            let x = x_c.clone_tensor().unwrap().with_requires_grad(true);
            let w = w_c.clone_tensor().unwrap().with_requires_grad(true);
            let b = b_c.clone_tensor().unwrap().with_requires_grad(true);
            let col = ColwiseParallelLinear::from_full_tensors(&w, Some(&b), pg, true).unwrap();
            let y = col.forward(&x).unwrap();
            y.mul(&lw_c)
                .unwrap()
                .sum_dims(&[], false)
                .unwrap()
                .backward()
                .unwrap();
            (
                y.to_f32_vec().unwrap(),
                x.grad().unwrap().to_f32_vec().unwrap(),
                col.full_grad_weight()
                    .unwrap()
                    .unwrap()
                    .to_f32_vec()
                    .unwrap(),
            )
        });
        assert_close(
            "standalone col y",
            &col_res[0].0,
            &out_ref.to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "standalone col gx",
            &col_res[0].1,
            &x_ref.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "standalone col gw",
            &col_res[0].2,
            &w_ref.grad().unwrap().to_f32_vec()?,
            1e-5,
        );

        // Standalone Rowwise with input_is_parallel = false
        let x2_ref = x_init.clone_tensor()?.with_requires_grad(true);
        let w2_ref = w_init.clone_tensor()?.with_requires_grad(true);
        let b2_ref = b_init.clone_tensor()?.with_requires_grad(true);
        let out2_ref = linear_matmul_nd(&x2_ref, &w2_ref, Some(&b2_ref))?;
        out2_ref.mul(&lw)?.sum_dims(&[], false)?.backward()?;

        let groups2 = make_groups(DistBackend::InProc, 2)?;
        let x2_c = x_init.clone_tensor()?;
        let w2_c = w_init.clone_tensor()?;
        let b2_c = b_init.clone_tensor()?;
        let lw2_c = lw.clone_tensor()?;
        let row_res = run_ranks(groups2, move |pg| {
            let x = x2_c.clone_tensor().unwrap().with_requires_grad(true);
            let w = w2_c.clone_tensor().unwrap().with_requires_grad(true);
            let b = b2_c.clone_tensor().unwrap().with_requires_grad(true);
            let row = RowwiseParallelLinear::from_full_tensors(&w, Some(&b), pg, false).unwrap();
            let y = row.forward(&x).unwrap();
            y.mul(&lw2_c)
                .unwrap()
                .sum_dims(&[], false)
                .unwrap()
                .backward()
                .unwrap();
            (
                y.to_f32_vec().unwrap(),
                x.grad().unwrap().to_f32_vec().unwrap(),
                row.full_grad_weight()
                    .unwrap()
                    .unwrap()
                    .to_f32_vec()
                    .unwrap(),
            )
        });
        assert_close(
            "standalone row y",
            &row_res[0].0,
            &out2_ref.to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "standalone row gx",
            &row_res[0].1,
            &x2_ref.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "standalone row gw",
            &row_res[0].2,
            &w2_ref.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn sequence_parallel_rmsnorm_and_layernorm_match_single_rank_inproc_and_tcp() -> FireResult<()>
    {
        let x_init = Tensor::deterministic_sin(&[2, 4, 6], 750.0, 0.8, Device::Cpu)?;
        let w_init = Tensor::deterministic_sin(&[6], 751.0, 0.5, Device::Cpu)?;
        let b_init = Tensor::deterministic_sin(&[6], 752.0, 0.3, Device::Cpu)?;
        let eps = 1e-5f32;
        let loss_w = deterministic_weight(&[2, 4, 6], Device::Cpu)?;

        // Single-rank RMSNorm reference
        let x_rms_ref = x_init.clone_tensor()?.with_requires_grad(true);
        let w_rms_ref = w_init.clone_tensor()?.with_requires_grad(true);
        let y_rms_ref = x_rms_ref.rms_norm(&w_rms_ref, eps)?;
        y_rms_ref.mul(&loss_w)?.sum_dims(&[], false)?.backward()?;

        // Single-rank LayerNorm reference
        let x_ln_ref = x_init.clone_tensor()?.with_requires_grad(true);
        let w_ln_ref = w_init.clone_tensor()?.with_requires_grad(true);
        let b_ln_ref = b_init.clone_tensor()?.with_requires_grad(true);
        let y_ln_ref = x_ln_ref.layer_norm(&w_ln_ref, &b_ln_ref, eps)?;
        y_ln_ref.mul(&loss_w)?.sum_dims(&[], false)?.backward()?;

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2)?;
            let x_c = x_init.clone_tensor()?;
            let w_c = w_init.clone_tensor()?;
            let b_c = b_init.clone_tensor()?;
            let lw_c = loss_w.clone_tensor()?;

            let res = run_ranks(groups, move |pg| {
                let r = pg.rank();
                let t_local = 2usize;
                let lw_shard = lw_c.narrow(1, r * t_local, t_local).unwrap();

                // 1. SequenceParallelRMSNorm (automatic grad_w all-reduce during backward!)
                let x_rms = x_c
                    .narrow(1, r * t_local, t_local)
                    .unwrap()
                    .clone_tensor()
                    .unwrap()
                    .with_requires_grad(true);
                let w_rms = w_c.clone_tensor().unwrap().with_requires_grad(true);
                let sp_rms =
                    SequenceParallelRMSNorm::from_weight(w_rms.clone(), eps, Arc::clone(&pg))
                        .unwrap();
                let y_rms_shard = sp_rms.forward(&x_rms).unwrap();
                y_rms_shard
                    .mul(&lw_shard)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap()
                    .backward()
                    .unwrap();
                let y_rms_full = all_gather_along_dim(&y_rms_shard, 1, &pg).unwrap();
                let gx_rms_full = all_gather_along_dim(&x_rms.grad().unwrap(), 1, &pg).unwrap();
                let gw_rms = w_rms.grad().unwrap();

                // 2. SequenceParallelLayerNorm (automatic grad_w & grad_b all-reduce during backward!)
                let x_ln = x_c
                    .narrow(1, r * t_local, t_local)
                    .unwrap()
                    .clone_tensor()
                    .unwrap()
                    .with_requires_grad(true);
                let w_ln = w_c.clone_tensor().unwrap().with_requires_grad(true);
                let b_ln = b_c.clone_tensor().unwrap().with_requires_grad(true);
                let sp_ln = SequenceParallelLayerNorm::from_tensors(
                    w_ln.clone(),
                    b_ln.clone(),
                    eps,
                    Arc::clone(&pg),
                )
                .unwrap();
                let y_ln_shard = sp_ln.forward(&x_ln).unwrap();
                y_ln_shard
                    .mul(&lw_shard)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap()
                    .backward()
                    .unwrap();
                let y_ln_full = all_gather_along_dim(&y_ln_shard, 1, &pg).unwrap();
                let gx_ln_full = all_gather_along_dim(&x_ln.grad().unwrap(), 1, &pg).unwrap();
                let gw_ln = w_ln.grad().unwrap();
                let gb_ln = b_ln.grad().unwrap();

                (
                    y_rms_full.to_f32_vec().unwrap(),
                    gx_rms_full.to_f32_vec().unwrap(),
                    gw_rms.to_f32_vec().unwrap(),
                    y_ln_full.to_f32_vec().unwrap(),
                    gx_ln_full.to_f32_vec().unwrap(),
                    gw_ln.to_f32_vec().unwrap(),
                    gb_ln.to_f32_vec().unwrap(),
                )
            });

            // Both ranks must agree identically on gathered outputs and synced norm parameter grads.
            assert_eq!(res[0], res[1]);
            assert_close("sp_rms y", &res[0].0, &y_rms_ref.to_f32_vec()?, 1e-5);
            assert_close(
                "sp_rms gx",
                &res[0].1,
                &x_rms_ref.grad().unwrap().to_f32_vec()?,
                1e-5,
            );
            assert_close(
                "sp_rms gw",
                &res[0].2,
                &w_rms_ref.grad().unwrap().to_f32_vec()?,
                1e-5,
            );

            assert_close("sp_ln y", &res[0].3, &y_ln_ref.to_f32_vec()?, 1e-5);
            assert_close(
                "sp_ln gx",
                &res[0].4,
                &x_ln_ref.grad().unwrap().to_f32_vec()?,
                1e-5,
            );
            assert_close(
                "sp_ln gw",
                &res[0].5,
                &w_ln_ref.grad().unwrap().to_f32_vec()?,
                1e-5,
            );
            assert_close(
                "sp_ln gb",
                &res[0].6,
                &b_ln_ref.grad().unwrap().to_f32_vec()?,
                1e-5,
            );
        }
        Ok(())
    }

    #[test]
    fn sequence_parallel_plus_tensor_parallel_mlp_block_parity() -> FireResult<()> {
        // End-to-end Megatron-LM SP+TP block:
        // x_sp [B, T/W, D] -> SequenceParallelRMSNorm -> all_gather_tp_region(seq)
        // -> sharded Colwise -> GeLU -> sharded Rowwise -> reduce_scatter_tp_region(seq) -> y_sp [B, T/W, D]
        let x_init = Tensor::deterministic_sin(&[2, 4, 4], 760.0, 0.8, Device::Cpu)?;
        let w_rms_init = Tensor::deterministic_sin(&[4], 761.0, 0.5, Device::Cpu)?;
        let wc_init = Tensor::deterministic_sin(&[6, 4], 762.0, 0.5, Device::Cpu)?;
        let wr_init = Tensor::deterministic_sin(&[4, 6], 763.0, 0.5, Device::Cpu)?;
        let eps = 1e-5f32;
        let loss_w = deterministic_weight(&[2, 4, 4], Device::Cpu)?;

        // Single-rank reference
        let x_ref = x_init.clone_tensor()?.with_requires_grad(true);
        let w_rms_ref = w_rms_init.clone_tensor()?.with_requires_grad(true);
        let wc_ref = wc_init.clone_tensor()?.with_requires_grad(true);
        let wr_ref = wr_init.clone_tensor()?.with_requires_grad(true);
        let n_ref = x_ref.rms_norm(&w_rms_ref, eps)?;
        let h_ref = linear_matmul_nd(&n_ref, &wc_ref, None)?.gelu()?;
        let y_ref = linear_matmul_nd(&h_ref, &wr_ref, None)?;
        y_ref.mul(&loss_w)?.sum_dims(&[], false)?.backward()?;

        let groups = make_groups(DistBackend::InProc, 2)?;
        let x_c = x_init.clone_tensor()?;
        let w_rms_c = w_rms_init.clone_tensor()?;
        let wc_c = wc_init.clone_tensor()?;
        let wr_c = wr_init.clone_tensor()?;
        let lw_c = loss_w.clone_tensor()?;

        let res = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let t_local = 2usize;
            let x_sp = x_c
                .narrow(1, r * t_local, t_local)
                .unwrap()
                .clone_tensor()
                .unwrap()
                .with_requires_grad(true);
            let w_rms = w_rms_c.clone_tensor().unwrap().with_requires_grad(true);
            let wc_local = wc_c
                .narrow(0, r * 3, 3)
                .unwrap()
                .clone_tensor()
                .unwrap()
                .with_requires_grad(true);
            let wr_local = wr_c
                .narrow(1, r * 3, 3)
                .unwrap()
                .clone_tensor()
                .unwrap()
                .with_requires_grad(true);
            let lw_sp = lw_c.narrow(1, r * t_local, t_local).unwrap();

            let sp_norm =
                SequenceParallelRMSNorm::from_weight(w_rms.clone(), eps, Arc::clone(&pg)).unwrap();
            let n_sp = sp_norm.forward(&x_sp).unwrap();
            let n_full = all_gather_tp_region(&n_sp, 1, Arc::clone(&pg)).unwrap();
            let h_tp = linear_matmul_nd(&n_full, &wc_local, None)
                .unwrap()
                .gelu()
                .unwrap();
            let partial = linear_matmul_nd(&h_tp, &wr_local, None).unwrap();
            let y_sp = reduce_scatter_tp_region(&partial, 1, Arc::clone(&pg)).unwrap();

            y_sp.mul(&lw_sp)
                .unwrap()
                .sum_dims(&[], false)
                .unwrap()
                .backward()
                .unwrap();

            let y_full = all_gather_along_dim(&y_sp, 1, &pg).unwrap();
            let gx_full = all_gather_along_dim(&x_sp.grad().unwrap(), 1, &pg).unwrap();
            let gwc_full = all_gather_along_dim(&wc_local.grad().unwrap(), 0, &pg).unwrap();
            let gwr_full = all_gather_along_dim(&wr_local.grad().unwrap(), 1, &pg).unwrap();
            (
                y_full.to_f32_vec().unwrap(),
                gx_full.to_f32_vec().unwrap(),
                w_rms.grad().unwrap().to_f32_vec().unwrap(),
                gwc_full.to_f32_vec().unwrap(),
                gwr_full.to_f32_vec().unwrap(),
            )
        });

        assert_eq!(res[0], res[1]);
        assert_close("sp+tp y", &res[0].0, &y_ref.to_f32_vec()?, 1e-5);
        assert_close(
            "sp+tp gx",
            &res[0].1,
            &x_ref.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "sp+tp gw_rms",
            &res[0].2,
            &w_rms_ref.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "sp+tp gwc",
            &res[0].3,
            &wc_ref.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "sp+tp gwr",
            &res[0].4,
            &wr_ref.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn tp_sp_modules_to_device_dtype_converts_dtype_and_device_preserving_requires_grad(
    ) -> FireResult<()> {
        let pg = ProcessGroup::init_inproc(1)?.remove(0);

        let mut col =
            ColwiseParallelLinear::new(4, 6, true, 11, Device::Cpu, Arc::clone(&pg), true)?;
        let frozen_b = Tensor::zeros(&[4], DType::F32, Device::Cpu)?.with_requires_grad(false);
        let row_w =
            Tensor::deterministic_sin(&[4, 6], 12.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let mut row = RowwiseParallelLinear::from_full_tensors(
            &row_w,
            Some(&frozen_b),
            Arc::clone(&pg),
            false,
        )?;
        let mut sp_rms = SequenceParallelRMSNorm::new(4, 1e-5, Device::Cpu, Arc::clone(&pg))?;
        let mut sp_ln = SequenceParallelLayerNorm::new(4, 1e-5, Device::Cpu, Arc::clone(&pg))?;

        // Convert F32 -> F64 and verify dtypes, requires_grad flags, and live F64 forward.
        col.to_device_dtype(None, Some(DType::F64))?;
        row.to_device_dtype(None, Some(DType::F64))?;
        sp_rms.to_device_dtype(None, Some(DType::F64))?;
        sp_ln.to_device_dtype(None, Some(DType::F64))?;

        assert_eq!(col.weight().dtype(), DType::F64);
        assert!(col.weight().requires_grad());
        assert_eq!(col.bias().expect("col.bias").dtype(), DType::F64);
        assert!(col.bias().expect("col.bias").requires_grad());

        assert_eq!(row.weight().dtype(), DType::F64);
        assert!(row.weight().requires_grad());
        assert_eq!(row.bias().expect("row.bias").dtype(), DType::F64);
        assert!(!row.bias().expect("row.bias").requires_grad());

        assert_eq!(sp_rms.weight().dtype(), DType::F64);
        assert!(sp_rms.weight().requires_grad());
        assert_eq!(sp_ln.weight().dtype(), DType::F64);
        assert!(sp_ln.weight().requires_grad());
        assert_eq!(sp_ln.bias().dtype(), DType::F64);
        assert!(sp_ln.bias().requires_grad());

        let x64 =
            Tensor::deterministic_sin(&[2, 4], 15.0, 0.5, Device::Cpu)?.to_dtype(DType::F64)?;
        let h64 = col.forward(&x64)?;
        assert_eq!(h64.dtype(), DType::F64);
        let y64 = row.forward(&h64)?;
        assert_eq!(y64.dtype(), DType::F64);
        assert_eq!(sp_rms.forward(&y64)?.dtype(), DType::F64);
        assert_eq!(sp_ln.forward(&y64)?.dtype(), DType::F64);

        // Convert F64 -> BF16 and verify dtype & requires_grad preserved.
        col.to_device_dtype(None, Some(DType::BF16))?;
        row.to_device_dtype(None, Some(DType::BF16))?;
        sp_rms.to_device_dtype(None, Some(DType::BF16))?;
        sp_ln.to_device_dtype(None, Some(DType::BF16))?;

        assert_eq!(col.weight().dtype(), DType::BF16);
        assert!(col.weight().requires_grad());
        assert_eq!(col.bias().expect("col.bias").dtype(), DType::BF16);
        assert_eq!(row.weight().dtype(), DType::BF16);
        assert!(row.weight().requires_grad());
        assert_eq!(row.bias().expect("row.bias").dtype(), DType::BF16);
        assert!(!row.bias().expect("row.bias").requires_grad());
        assert_eq!(sp_rms.weight().dtype(), DType::BF16);
        assert!(sp_rms.weight().requires_grad());
        assert_eq!(sp_ln.weight().dtype(), DType::BF16);
        assert!(sp_ln.weight().requires_grad());
        assert_eq!(sp_ln.bias().dtype(), DType::BF16);
        assert!(sp_ln.bias().requires_grad());

        // Move Cpu -> Device::Meta and verify device & requires_grad preserved.
        col.to_device_dtype(Some(Device::Meta), None)?;
        row.to_device_dtype(Some(Device::Meta), None)?;
        sp_rms.to_device_dtype(Some(Device::Meta), None)?;
        sp_ln.to_device_dtype(Some(Device::Meta), None)?;

        assert_eq!(col.weight().device(), Device::Meta);
        assert!(col.weight().requires_grad());
        assert_eq!(col.bias().expect("col.bias").device(), Device::Meta);
        assert_eq!(row.weight().device(), Device::Meta);
        assert!(row.weight().requires_grad());
        assert_eq!(row.bias().expect("row.bias").device(), Device::Meta);
        assert!(!row.bias().expect("row.bias").requires_grad());
        assert_eq!(sp_rms.weight().device(), Device::Meta);
        assert!(sp_rms.weight().requires_grad());
        assert_eq!(sp_ln.weight().device(), Device::Meta);
        assert!(sp_ln.weight().requires_grad());
        assert_eq!(sp_ln.bias().device(), Device::Meta);
        assert!(sp_ln.bias().requires_grad());
        Ok(())
    }
}
