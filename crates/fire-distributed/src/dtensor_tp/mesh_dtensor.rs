//! 1D/2D `DeviceMesh`, `Placement`, `DTensor`, and differentiable autograd collectives.

use std::sync::Arc;

use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{FireError, FireResult, Shape};

use crate::collectives::{all_gather, all_reduce, reduce_scatter_tensor};
use crate::group::{DistReduceOp, ProcessGroup};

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

fn validate_axis(op: &str, rank: usize, dim: usize) -> FireResult<()> {
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dim {dim} out of range for tensor rank {rank}"
        )));
    }
    Ok(())
}

pub(super) fn validate_divisible(
    op: &str,
    size: usize,
    world_size: usize,
    dim: usize,
) -> FireResult<()> {
    if !size.is_multiple_of(world_size) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} size ({size}) must be divisible by world_size ({world_size})"
        )));
    }
    Ok(())
}

/// All-gathers `x` across `pg` and concatenates along arbitrary axis `dim` under `no_grad`.
pub(super) fn all_gather_along_dim(
    x: &Tensor,
    dim: usize,
    pg: &Arc<ProcessGroup>,
) -> FireResult<Tensor> {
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
