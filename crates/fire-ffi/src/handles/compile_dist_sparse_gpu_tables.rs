//! Handle tables for compiled graphs, distributed groups, sparse tensors, export, and GPU.

use std::sync::Arc;

use fire_compile::{CompiledGraph, GraphBuilder};
use fire_distributed::group::{ProcessGroup, WorkHandle};
use fire_distributions::{AnyDistribution, AnyTransform};
use fire_export::{ExportedProgram, ProfileSession};
use fire_sparse::{NestedTensor, SparseCooTensor, SparseCscTensor, SparseCsrTensor};
use fire_types::{FireError, FireResult};

use super::{
    lock_err, next_handle, registry, GpuEventHandle, GpuGraphHandle, GpuStreamHandle,
    JointGraphEntry,
};

pub(crate) fn insert_graph(g: GraphBuilder) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .graphs
            .lock()
            .map_err(|_| lock_err("graph"))?
            .insert(id, g)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_graph_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut GraphBuilder) -> FireResult<R>,
{
    let mut map = registry().graphs.lock().map_err(|_| lock_err("graph"))?;
    let g = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown graph handle {id}")))?;
    f(g)
}

pub(crate) fn take_graph(id: u64) -> FireResult<GraphBuilder> {
    let removed = {
        registry()
            .graphs
            .lock()
            .map_err(|_| lock_err("graph"))?
            .remove(&id)
    };
    removed.ok_or_else(|| FireError::InvalidArgument(format!("Unknown graph handle {id}")))
}

pub(crate) fn insert_compiled(c: CompiledGraph) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .compiled
            .lock()
            .map_err(|_| lock_err("compiled"))?
            .insert(id, c)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_compiled<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&CompiledGraph) -> FireResult<R>,
{
    let map = registry()
        .compiled
        .lock()
        .map_err(|_| lock_err("compiled"))?;
    let c = map
        .get(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown compiled graph handle {id}")))?;
    f(c)
}

pub(crate) fn remove_compiled(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .compiled
                .lock()
                .map_err(|_| lock_err("compiled"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_joint_graph(entry: JointGraphEntry) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .joint_graphs
            .lock()
            .map_err(|_| lock_err("joint_graph"))?
            .insert(id, entry)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_joint_graph<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&JointGraphEntry) -> FireResult<R>,
{
    let map = registry()
        .joint_graphs
        .lock()
        .map_err(|_| lock_err("joint_graph"))?;
    let entry = map.get(&id).ok_or_else(|| {
        FireError::InvalidArgument(format!("Unknown CompiledTrainingGraph handle {id}"))
    })?;
    f(entry)
}

pub(crate) fn remove_joint_graph(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .joint_graphs
                .lock()
                .map_err(|_| lock_err("joint_graph"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_process_group(pg: Arc<ProcessGroup>) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .process_groups
            .lock()
            .map_err(|_| lock_err("process_group"))?
            .insert(id, pg)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn get_process_group(id: u64) -> FireResult<Arc<ProcessGroup>> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null ProcessGroup handle (0)".into(),
        ));
    }
    registry()
        .process_groups
        .lock()
        .map_err(|_| lock_err("process_group"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown ProcessGroup handle {id}")))
}

pub(crate) fn remove_process_group(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .process_groups
                .lock()
                .map_err(|_| lock_err("process_group"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_dist_work(w: WorkHandle) -> FireResult<u64> {
    insert_dist_work_arc(Arc::new(w))
}

pub(crate) fn insert_dist_work_arc(w: Arc<WorkHandle>) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .dist_works
            .lock()
            .map_err(|_| lock_err("dist_work"))?
            .insert(id, w)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn get_dist_work(id: u64) -> FireResult<Arc<WorkHandle>> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null WorkHandle handle (0)".into(),
        ));
    }
    registry()
        .dist_works
        .lock()
        .map_err(|_| lock_err("dist_work"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown WorkHandle handle {id}")))
}

pub(crate) fn remove_dist_work(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .dist_works
                .lock()
                .map_err(|_| lock_err("dist_work"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

define_handle_ops! {
    field: distributions,
    ty: AnyDistribution,
    label: "Distribution",
    lock_name: "distribution",
    insert: insert_distribution,
    with: with_distribution,
    with_mut: with_distribution_mut,
    remove: remove_distribution,
}

define_handle_ops! {
    field: sparse_coo,
    ty: SparseCooTensor,
    label: "SparseCooTensor",
    lock_name: "sparse_coo",
    insert: insert_sparse_coo,
    with: with_sparse_coo,
    with_mut: with_sparse_coo_mut,
    remove: remove_sparse_coo,
}

define_handle_ops! {
    field: sparse_csr,
    ty: SparseCsrTensor,
    label: "SparseCsrTensor",
    lock_name: "sparse_csr",
    insert: insert_sparse_csr,
    with: with_sparse_csr,
    with_mut: with_sparse_csr_mut,
    remove: remove_sparse_csr,
}

define_handle_ops! {
    field: nested_tensors,
    ty: NestedTensor,
    label: "NestedTensor",
    lock_name: "nested_tensor",
    insert: insert_nested_tensor,
    with: with_nested_tensor,
    with_mut: with_nested_tensor_mut,
    remove: remove_nested_tensor,
}

define_handle_ops! {
    field: profiler_sessions,
    ty: ProfileSession,
    label: "ProfileSession",
    lock_name: "profiler_session",
    insert: insert_profiler_session,
    with: with_profiler_session,
    with_mut: with_profiler_session_mut,
    remove: remove_profiler_session,
}

define_handle_ops! {
    field: exported_programs,
    ty: ExportedProgram,
    label: "ExportedProgram",
    lock_name: "exported_program",
    insert: insert_exported_program,
    with: with_exported_program,
    with_mut: with_exported_program_mut,
    remove: remove_exported_program,
}

define_handle_ops! {
    field: blobs,
    ty: Vec<u8>,
    label: "Blob",
    lock_name: "blob",
    insert: insert_blob,
    with: with_blob,
    with_mut: with_blob_mut,
    remove: remove_blob,
}

define_handle_ops! {
    field: sparse_csc,
    ty: SparseCscTensor,
    label: "SparseCscTensor",
    lock_name: "sparse_csc",
    insert: insert_sparse_csc,
    with: with_sparse_csc,
    with_mut: with_sparse_csc_mut,
    remove: remove_sparse_csc,
}

define_handle_ops! {
    field: transforms,
    ty: AnyTransform,
    label: "Transform",
    lock_name: "transform",
    insert: insert_transform,
    with: with_transform,
    with_mut: with_transform_mut,
    remove: remove_transform,
}

define_handle_ops! {
    field: gpu_streams,
    ty: GpuStreamHandle,
    label: "GpuStream",
    lock_name: "gpu_stream",
    insert: insert_gpu_stream,
    with: with_gpu_stream,
    with_mut: with_gpu_stream_mut,
    remove: free_gpu_stream,
}

define_handle_ops! {
    field: gpu_events,
    ty: GpuEventHandle,
    label: "GpuEvent",
    lock_name: "gpu_event",
    insert: insert_gpu_event,
    with: with_gpu_event,
    with_mut: with_gpu_event_mut,
    remove: free_gpu_event,
}

define_handle_ops! {
    field: gpu_graphs,
    ty: GpuGraphHandle,
    label: "GpuGraph",
    lock_name: "gpu_graph",
    insert: insert_gpu_graph,
    with: with_gpu_graph,
    with_mut: with_gpu_graph_mut,
    remove: free_gpu_graph,
}

pub(crate) fn get_gpu_stream(id: u64) -> FireResult<GpuStreamHandle> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null GpuStream handle (0)".into(),
        ));
    }
    registry()
        .gpu_streams
        .lock()
        .map_err(|_| lock_err("gpu_stream"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown GpuStream handle {id}")))
}

pub(crate) fn get_gpu_event(id: u64) -> FireResult<GpuEventHandle> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null GpuEvent handle (0)".into(),
        ));
    }
    registry()
        .gpu_events
        .lock()
        .map_err(|_| lock_err("gpu_event"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown GpuEvent handle {id}")))
}

pub(crate) fn get_gpu_graph(id: u64) -> FireResult<GpuGraphHandle> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null GpuGraph handle (0)".into(),
        ));
    }
    registry()
        .gpu_graphs
        .lock()
        .map_err(|_| lock_err("gpu_graph"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown GpuGraph handle {id}")))
}
