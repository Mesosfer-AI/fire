//! Thread-safe opaque handle registry, FFI panic boundary, and thread-local error state.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use fire_backend::{CudaEvent, CudaGraph, CudaStream, HipGraph, RocmEvent, RocmStream};
use fire_compile::{CompiledGraph, CompiledTrainingGraph, GraphBuilder};
use fire_data::{DistributedSampler, TokenBatchLoader, WeightedRandomSampler};
use fire_distributed::group::{ProcessGroup, WorkHandle};
use fire_distributions::{AnyDistribution, AnyTransform};
use fire_export::{ExportedProgram, ProfileSession};
use fire_nn::fp8_linear::Float8Linear;
use fire_nn::{Int4Linear, Int8Linear, KVCache, Nf4Linear};
use fire_optim::{
    Adadelta, Adafactor, Adagrad, Adam, AdamW, AdamW8bit, Adamax, AveragedModel, Muon, NAdam,
    RAdam, RMSprop, Rprop, Sgd, SparseAdam, ASGD,
};
use fire_sparse::{NestedTensor, SparseCooTensor, SparseCscTensor, SparseCsrTensor};
use fire_tensor::hooks::HookHandle;
use fire_tensor::{GradScaler, Tensor};
use fire_types::{Device, FireError, Generator};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct GradScalerEntry {
    pub scaler: GradScaler,
    pub found_inf: bool,
}

pub(crate) struct JointGraphEntry {
    pub graph: CompiledTrainingGraph,
    pub requested_slots: Vec<usize>,
    pub device: Device,
}

#[derive(Clone)]
pub(crate) enum GpuStreamHandle {
    Cuda(CudaStream),
    Rocm(RocmStream),
}

#[derive(Clone)]
pub(crate) enum GpuEventHandle {
    Cuda(CudaEvent),
    Rocm(RocmEvent),
}

#[derive(Clone)]
pub(crate) enum GpuGraphHandle {
    Cuda(Arc<CudaGraph>),
    Rocm(Arc<HipGraph>),
}

struct Registry {
    tensors: Mutex<HashMap<u64, Tensor>>,
    graphs: Mutex<HashMap<u64, GraphBuilder>>,
    compiled: Mutex<HashMap<u64, CompiledGraph>>,
    int8_linears: Mutex<HashMap<u64, Int8Linear>>,
    adamw: Mutex<HashMap<u64, AdamW>>,
    adamw8bit: Mutex<HashMap<u64, AdamW8bit>>,
    sgd: Mutex<HashMap<u64, Sgd>>,
    muon: Mutex<HashMap<u64, Muon>>,
    generators: Mutex<HashMap<u64, Generator>>,
    grad_scalers: Mutex<HashMap<u64, GradScalerEntry>>,
    kv_caches: Mutex<HashMap<u64, KVCache>>,
    data_loaders: Mutex<HashMap<u64, TokenBatchLoader>>,
    joint_graphs: Mutex<HashMap<u64, JointGraphEntry>>,
    hooks: Mutex<HashMap<u64, HookHandle>>,
    process_groups: Mutex<HashMap<u64, Arc<ProcessGroup>>>,
    dist_works: Mutex<HashMap<u64, Arc<WorkHandle>>>,
    float8_linears: Mutex<HashMap<u64, Float8Linear>>,
    adam: Mutex<HashMap<u64, Adam>>,
    rmsprop: Mutex<HashMap<u64, RMSprop>>,
    adagrad: Mutex<HashMap<u64, Adagrad>>,
    adadelta: Mutex<HashMap<u64, Adadelta>>,
    nadam: Mutex<HashMap<u64, NAdam>>,
    radam: Mutex<HashMap<u64, RAdam>>,
    adafactor: Mutex<HashMap<u64, Adafactor>>,
    averaged_models: Mutex<HashMap<u64, AveragedModel>>,
    distributions: Mutex<HashMap<u64, AnyDistribution>>,
    sparse_coo: Mutex<HashMap<u64, SparseCooTensor>>,
    sparse_csr: Mutex<HashMap<u64, SparseCsrTensor>>,
    nested_tensors: Mutex<HashMap<u64, NestedTensor>>,
    profiler_sessions: Mutex<HashMap<u64, ProfileSession>>,
    exported_programs: Mutex<HashMap<u64, ExportedProgram>>,
    blobs: Mutex<HashMap<u64, Vec<u8>>>,
    int4_linears: Mutex<HashMap<u64, Int4Linear>>,
    nf4_linears: Mutex<HashMap<u64, Nf4Linear>>,
    sparse_csc: Mutex<HashMap<u64, SparseCscTensor>>,
    adamax: Mutex<HashMap<u64, Adamax>>,
    asgd: Mutex<HashMap<u64, ASGD>>,
    rprop: Mutex<HashMap<u64, Rprop>>,
    sparse_adam: Mutex<HashMap<u64, SparseAdam>>,
    transforms: Mutex<HashMap<u64, AnyTransform>>,
    dist_samplers: Mutex<HashMap<u64, DistributedSampler>>,
    weighted_samplers: Mutex<HashMap<u64, WeightedRandomSampler>>,
    gpu_streams: Mutex<HashMap<u64, GpuStreamHandle>>,
    gpu_events: Mutex<HashMap<u64, GpuEventHandle>>,
    gpu_graphs: Mutex<HashMap<u64, GpuGraphHandle>>,
}

static REGISTRY: OnceLock<Registry> = OnceLock::new();

fn registry() -> &'static Registry {
    REGISTRY.get_or_init(|| Registry {
        tensors: Mutex::new(HashMap::new()),
        graphs: Mutex::new(HashMap::new()),
        compiled: Mutex::new(HashMap::new()),
        int8_linears: Mutex::new(HashMap::new()),
        adamw: Mutex::new(HashMap::new()),
        adamw8bit: Mutex::new(HashMap::new()),
        sgd: Mutex::new(HashMap::new()),
        muon: Mutex::new(HashMap::new()),
        generators: Mutex::new(HashMap::new()),
        grad_scalers: Mutex::new(HashMap::new()),
        kv_caches: Mutex::new(HashMap::new()),
        data_loaders: Mutex::new(HashMap::new()),
        joint_graphs: Mutex::new(HashMap::new()),
        hooks: Mutex::new(HashMap::new()),
        process_groups: Mutex::new(HashMap::new()),
        dist_works: Mutex::new(HashMap::new()),
        float8_linears: Mutex::new(HashMap::new()),
        adam: Mutex::new(HashMap::new()),
        rmsprop: Mutex::new(HashMap::new()),
        adagrad: Mutex::new(HashMap::new()),
        adadelta: Mutex::new(HashMap::new()),
        nadam: Mutex::new(HashMap::new()),
        radam: Mutex::new(HashMap::new()),
        adafactor: Mutex::new(HashMap::new()),
        averaged_models: Mutex::new(HashMap::new()),
        distributions: Mutex::new(HashMap::new()),
        sparse_coo: Mutex::new(HashMap::new()),
        sparse_csr: Mutex::new(HashMap::new()),
        nested_tensors: Mutex::new(HashMap::new()),
        profiler_sessions: Mutex::new(HashMap::new()),
        exported_programs: Mutex::new(HashMap::new()),
        blobs: Mutex::new(HashMap::new()),
        int4_linears: Mutex::new(HashMap::new()),
        nf4_linears: Mutex::new(HashMap::new()),
        sparse_csc: Mutex::new(HashMap::new()),
        adamax: Mutex::new(HashMap::new()),
        asgd: Mutex::new(HashMap::new()),
        rprop: Mutex::new(HashMap::new()),
        sparse_adam: Mutex::new(HashMap::new()),
        transforms: Mutex::new(HashMap::new()),
        dist_samplers: Mutex::new(HashMap::new()),
        weighted_samplers: Mutex::new(HashMap::new()),
        gpu_streams: Mutex::new(HashMap::new()),
        gpu_events: Mutex::new(HashMap::new()),
        gpu_graphs: Mutex::new(HashMap::new()),
    })
}

fn next_handle() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

fn lock_err(kind: &str) -> FireError {
    FireError::BackendError(format!("Poisoned FFI {kind} registry lock"))
}

macro_rules! define_handle_ops {
    (
        field: $field:ident,
        ty: $ty:ty,
        label: $label:expr,
        lock_name: $lock_name:expr,
        insert: $insert_fn:ident,
        with: $with_fn:ident,
        with_mut: $with_mut_fn:ident,
        remove: $remove_fn:ident $(,)?
    ) => {
        #[allow(dead_code)]
        pub(crate) fn $insert_fn(val: $ty) -> FireResult<u64> {
            let id = next_handle();
            let prev = {
                registry()
                    .$field
                    .lock()
                    .map_err(|_| lock_err($lock_name))?
                    .insert(id, val)
            };
            #[allow(clippy::drop_non_drop)]
            drop(prev);
            Ok(id)
        }

        #[allow(dead_code)]
        pub(crate) fn $with_fn<F, R>(id: u64, f: F) -> FireResult<R>
        where
            F: FnOnce(&$ty) -> FireResult<R>,
        {
            if id == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "Null {} handle (0)",
                    $label
                )));
            }
            let map = registry().$field.lock().map_err(|_| lock_err($lock_name))?;
            let item = map.get(&id).ok_or_else(|| {
                FireError::InvalidArgument(format!("Unknown {} handle {id}", $label))
            })?;
            f(item)
        }

        #[allow(dead_code)]
        pub(crate) fn $with_mut_fn<F, R>(id: u64, f: F) -> FireResult<R>
        where
            F: FnOnce(&mut $ty) -> FireResult<R>,
        {
            if id == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "Null {} handle (0)",
                    $label
                )));
            }
            let mut map = registry().$field.lock().map_err(|_| lock_err($lock_name))?;
            let item = map.get_mut(&id).ok_or_else(|| {
                FireError::InvalidArgument(format!("Unknown {} handle {id}", $label))
            })?;
            f(item)
        }

        #[allow(dead_code)]
        pub(crate) fn $remove_fn(id: u64) -> FireResult<()> {
            if id != 0 {
                let removed = {
                    registry()
                        .$field
                        .lock()
                        .map_err(|_| lock_err($lock_name))?
                        .remove(&id)
                };
                #[allow(clippy::drop_non_drop)]
                drop(removed);
            }
            Ok(())
        }
    };
}

mod compile_dist_sparse_gpu_tables;
mod core_nn_optim_tables;
pub mod error_catch;

pub(crate) use compile_dist_sparse_gpu_tables::*;
pub(crate) use core_nn_optim_tables::*;
pub use error_catch::*;
pub(crate) use error_catch::{
    catch_cstring, catch_handle, catch_i32, catch_i64, catch_isize, catch_ptr, catch_status,
    clear_last_error, decode_device, decode_dtype, encode_device, encode_dtype, read_cstr,
    read_slice, set_last_error, set_last_error_raw, validate_out_ptr, write_out_scalar,
    write_out_slice, write_slice,
};
