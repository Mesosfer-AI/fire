//! Handle tables for tensors, quantized/FP8 modules, optimizers, RNG, AMP, data, and hooks.

use fire_data::{DistributedSampler, TokenBatchLoader, WeightedRandomSampler};
use fire_nn::fp8_linear::Float8Linear;
use fire_nn::{Int4Linear, Int8Linear, KVCache, Nf4Linear};
use fire_optim::{
    Adadelta, Adafactor, Adagrad, Adam, AdamW, AdamW8bit, Adamax, AveragedModel, Muon, NAdam,
    RAdam, RMSprop, Rprop, Sgd, SparseAdam, ASGD,
};
use fire_tensor::hooks::HookHandle;
use fire_tensor::{GradScaler, Tensor};
use fire_types::{FireError, FireResult, Generator};

use super::{lock_err, next_handle, registry, GradScalerEntry};

pub(crate) fn insert_tensor(t: Tensor) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .tensors
            .lock()
            .map_err(|_| lock_err("tensor"))?
            .insert(id, t)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn get_tensor(id: u64) -> FireResult<Tensor> {
    if id == 0 {
        return Err(FireError::InvalidArgument("Null tensor handle (0)".into()));
    }
    registry()
        .tensors
        .lock()
        .map_err(|_| lock_err("tensor"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown tensor handle {id}")))
}

pub(crate) fn replace_tensor(id: u64, t: Tensor) -> FireResult<()> {
    if id == 0 {
        return Err(FireError::InvalidArgument("Null tensor handle (0)".into()));
    }
    let old = {
        let mut map = registry().tensors.lock().map_err(|_| lock_err("tensor"))?;
        let slot = map
            .get_mut(&id)
            .ok_or_else(|| FireError::InvalidArgument(format!("Unknown tensor handle {id}")))?;
        std::mem::replace(slot, t)
    };
    drop(old);
    Ok(())
}

/// Atomically updates tensor handle `id` under `registry().tensors` lock (eliminating TOCTOU
/// races) and drops the previous `Tensor` value only AFTER releasing the registry mutex.
pub(crate) fn update_tensor<F>(id: u64, f: F) -> FireResult<()>
where
    F: FnOnce(&mut Tensor) -> FireResult<()>,
{
    if id == 0 {
        return Err(FireError::InvalidArgument("Null tensor handle (0)".into()));
    }
    let (res, deferred_drop) = {
        let mut map = registry().tensors.lock().map_err(|_| lock_err("tensor"))?;
        match map.get_mut(&id) {
            Some(slot) => {
                let mut next = slot.clone();
                match f(&mut next) {
                    Ok(()) => {
                        let old = std::mem::replace(slot, next);
                        (Ok(()), Some(old))
                    }
                    Err(err) => (Err(err), Some(next)),
                }
            }
            None => (
                Err(FireError::InvalidArgument(format!(
                    "Unknown tensor handle {id}"
                ))),
                None,
            ),
        }
    };
    drop(deferred_drop);
    res
}

pub(crate) fn take_tensor(id: u64) -> FireResult<Tensor> {
    if id == 0 {
        return Err(FireError::InvalidArgument("Null tensor handle (0)".into()));
    }
    let removed = {
        registry()
            .tensors
            .lock()
            .map_err(|_| lock_err("tensor"))?
            .remove(&id)
    };
    removed.ok_or_else(|| FireError::InvalidArgument(format!("Unknown tensor handle {id}")))
}

pub(crate) fn remove_tensor(id: u64) -> FireResult<()> {
    if id == 0 {
        return Ok(());
    }
    let removed = {
        registry()
            .tensors
            .lock()
            .map_err(|_| lock_err("tensor"))?
            .remove(&id)
    };
    drop(removed);
    Ok(())
}

pub(crate) fn insert_int8_linear(lin: Int8Linear) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .int8_linears
            .lock()
            .map_err(|_| lock_err("int8_linear"))?
            .insert(id, lin)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_int8_linear<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&Int8Linear) -> FireResult<R>,
{
    let map = registry()
        .int8_linears
        .lock()
        .map_err(|_| lock_err("int8_linear"))?;
    let lin = map
        .get(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Int8Linear handle {id}")))?;
    f(lin)
}

pub(crate) fn remove_int8_linear(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .int8_linears
                .lock()
                .map_err(|_| lock_err("int8_linear"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_adamw(opt: AdamW) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .adamw
            .lock()
            .map_err(|_| lock_err("adamw"))?
            .insert(id, opt)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_adamw_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut AdamW) -> FireResult<R>,
{
    let mut map = registry().adamw.lock().map_err(|_| lock_err("adamw"))?;
    let opt = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown AdamW handle {id}")))?;
    f(opt)
}

pub(crate) fn remove_adamw(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .adamw
                .lock()
                .map_err(|_| lock_err("adamw"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_adamw8bit(opt: AdamW8bit) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .adamw8bit
            .lock()
            .map_err(|_| lock_err("adamw8bit"))?
            .insert(id, opt)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_adamw8bit_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut AdamW8bit) -> FireResult<R>,
{
    let mut map = registry()
        .adamw8bit
        .lock()
        .map_err(|_| lock_err("adamw8bit"))?;
    let opt = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown AdamW8bit handle {id}")))?;
    f(opt)
}

pub(crate) fn remove_adamw8bit(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .adamw8bit
                .lock()
                .map_err(|_| lock_err("adamw8bit"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_sgd(opt: Sgd) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .sgd
            .lock()
            .map_err(|_| lock_err("sgd"))?
            .insert(id, opt)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_sgd_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Sgd) -> FireResult<R>,
{
    let mut map = registry().sgd.lock().map_err(|_| lock_err("sgd"))?;
    let opt = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Sgd handle {id}")))?;
    f(opt)
}

pub(crate) fn remove_sgd(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .sgd
                .lock()
                .map_err(|_| lock_err("sgd"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_generator(g: Generator) -> FireResult<u64> {
    let id = next_handle();
    let _prev = {
        registry()
            .generators
            .lock()
            .map_err(|_| lock_err("generator"))?
            .insert(id, g)
    };
    Ok(id)
}

pub(crate) fn with_generator_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Generator) -> FireResult<R>,
{
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null generator handle (0)".into(),
        ));
    }
    let mut map = registry()
        .generators
        .lock()
        .map_err(|_| lock_err("generator"))?;
    let g = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Generator handle {id}")))?;
    f(g)
}

pub(crate) fn remove_generator(id: u64) -> FireResult<()> {
    if id != 0 {
        let _removed = {
            registry()
                .generators
                .lock()
                .map_err(|_| lock_err("generator"))?
                .remove(&id)
        };
    }
    Ok(())
}

pub(crate) fn insert_muon(opt: Muon) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .muon
            .lock()
            .map_err(|_| lock_err("muon"))?
            .insert(id, opt)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_muon_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Muon) -> FireResult<R>,
{
    let mut map = registry().muon.lock().map_err(|_| lock_err("muon"))?;
    let opt = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Muon handle {id}")))?;
    f(opt)
}

pub(crate) fn remove_muon(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .muon
                .lock()
                .map_err(|_| lock_err("muon"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_grad_scaler(s: GradScaler) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .grad_scalers
            .lock()
            .map_err(|_| lock_err("grad_scaler"))?
            .insert(
                id,
                GradScalerEntry {
                    scaler: s,
                    found_inf: false,
                },
            )
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_grad_scaler_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut GradScalerEntry) -> FireResult<R>,
{
    let mut map = registry()
        .grad_scalers
        .lock()
        .map_err(|_| lock_err("grad_scaler"))?;
    let s = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown GradScaler handle {id}")))?;
    f(s)
}

pub(crate) fn remove_grad_scaler(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .grad_scalers
                .lock()
                .map_err(|_| lock_err("grad_scaler"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_kv_cache(c: KVCache) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .kv_caches
            .lock()
            .map_err(|_| lock_err("kv_cache"))?
            .insert(id, c)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_kv_cache_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut KVCache) -> FireResult<R>,
{
    let mut map = registry()
        .kv_caches
        .lock()
        .map_err(|_| lock_err("kv_cache"))?;
    let c = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown KVCache handle {id}")))?;
    f(c)
}

pub(crate) fn remove_kv_cache(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .kv_caches
                .lock()
                .map_err(|_| lock_err("kv_cache"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_data_loader(loader: TokenBatchLoader) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .data_loaders
            .lock()
            .map_err(|_| lock_err("data_loader"))?
            .insert(id, loader)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_data_loader_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut TokenBatchLoader) -> FireResult<R>,
{
    let mut map = registry()
        .data_loaders
        .lock()
        .map_err(|_| lock_err("data_loader"))?;
    let loader = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown DataLoader handle {id}")))?;
    f(loader)
}

pub(crate) fn remove_data_loader(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .data_loaders
                .lock()
                .map_err(|_| lock_err("data_loader"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_hook(h: HookHandle) -> FireResult<u64> {
    let id = next_handle();
    let _prev = {
        registry()
            .hooks
            .lock()
            .map_err(|_| lock_err("hook"))?
            .insert(id, h)
    };
    Ok(id)
}

pub(crate) fn take_hook(id: u64) -> FireResult<Option<HookHandle>> {
    if id == 0 {
        return Ok(None);
    }
    let removed = {
        registry()
            .hooks
            .lock()
            .map_err(|_| lock_err("hook"))?
            .remove(&id)
    };
    Ok(removed)
}

pub(crate) fn insert_float8_linear(fl: Float8Linear) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .float8_linears
            .lock()
            .map_err(|_| lock_err("float8_linear"))?
            .insert(id, fl)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_float8_linear<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&Float8Linear) -> FireResult<R>,
{
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null Float8Linear handle (0)".into(),
        ));
    }
    let map = registry()
        .float8_linears
        .lock()
        .map_err(|_| lock_err("float8_linear"))?;
    let fl = map
        .get(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Float8Linear handle {id}")))?;
    f(fl)
}

pub(crate) fn remove_float8_linear(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .float8_linears
                .lock()
                .map_err(|_| lock_err("float8_linear"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

define_handle_ops! {
    field: adam,
    ty: Adam,
    label: "Adam",
    lock_name: "adam",
    insert: insert_adam,
    with: with_adam,
    with_mut: with_adam_mut,
    remove: remove_adam,
}

define_handle_ops! {
    field: rmsprop,
    ty: RMSprop,
    label: "RMSprop",
    lock_name: "rmsprop",
    insert: insert_rmsprop,
    with: with_rmsprop,
    with_mut: with_rmsprop_mut,
    remove: remove_rmsprop,
}

define_handle_ops! {
    field: adagrad,
    ty: Adagrad,
    label: "Adagrad",
    lock_name: "adagrad",
    insert: insert_adagrad,
    with: with_adagrad,
    with_mut: with_adagrad_mut,
    remove: remove_adagrad,
}

define_handle_ops! {
    field: adadelta,
    ty: Adadelta,
    label: "Adadelta",
    lock_name: "adadelta",
    insert: insert_adadelta,
    with: with_adadelta,
    with_mut: with_adadelta_mut,
    remove: remove_adadelta,
}

define_handle_ops! {
    field: nadam,
    ty: NAdam,
    label: "NAdam",
    lock_name: "nadam",
    insert: insert_nadam,
    with: with_nadam,
    with_mut: with_nadam_mut,
    remove: remove_nadam,
}

define_handle_ops! {
    field: radam,
    ty: RAdam,
    label: "RAdam",
    lock_name: "radam",
    insert: insert_radam,
    with: with_radam,
    with_mut: with_radam_mut,
    remove: remove_radam,
}

define_handle_ops! {
    field: adafactor,
    ty: Adafactor,
    label: "Adafactor",
    lock_name: "adafactor",
    insert: insert_adafactor,
    with: with_adafactor,
    with_mut: with_adafactor_mut,
    remove: remove_adafactor,
}

define_handle_ops! {
    field: averaged_models,
    ty: AveragedModel,
    label: "AveragedModel",
    lock_name: "averaged_model",
    insert: insert_averaged_model,
    with: with_averaged_model,
    with_mut: with_averaged_model_mut,
    remove: remove_averaged_model,
}

define_handle_ops! {
    field: int4_linears,
    ty: Int4Linear,
    label: "Int4Linear",
    lock_name: "int4_linear",
    insert: insert_int4_linear,
    with: with_int4_linear,
    with_mut: with_int4_linear_mut,
    remove: remove_int4_linear,
}

define_handle_ops! {
    field: nf4_linears,
    ty: Nf4Linear,
    label: "Nf4Linear",
    lock_name: "nf4_linear",
    insert: insert_nf4_linear,
    with: with_nf4_linear,
    with_mut: with_nf4_linear_mut,
    remove: remove_nf4_linear,
}

define_handle_ops! {
    field: adamax,
    ty: Adamax,
    label: "Adamax",
    lock_name: "adamax",
    insert: insert_adamax,
    with: with_adamax,
    with_mut: with_adamax_mut,
    remove: remove_adamax,
}

define_handle_ops! {
    field: asgd,
    ty: ASGD,
    label: "ASGD",
    lock_name: "asgd",
    insert: insert_asgd,
    with: with_asgd,
    with_mut: with_asgd_mut,
    remove: remove_asgd,
}

define_handle_ops! {
    field: rprop,
    ty: Rprop,
    label: "Rprop",
    lock_name: "rprop",
    insert: insert_rprop,
    with: with_rprop,
    with_mut: with_rprop_mut,
    remove: remove_rprop,
}

define_handle_ops! {
    field: sparse_adam,
    ty: SparseAdam,
    label: "SparseAdam",
    lock_name: "sparse_adam",
    insert: insert_sparse_adam,
    with: with_sparse_adam,
    with_mut: with_sparse_adam_mut,
    remove: remove_sparse_adam,
}

define_handle_ops! {
    field: dist_samplers,
    ty: DistributedSampler,
    label: "DistributedSampler",
    lock_name: "dist_sampler",
    insert: insert_dist_sampler,
    with: with_dist_sampler,
    with_mut: with_dist_sampler_mut,
    remove: free_dist_sampler,
}

define_handle_ops! {
    field: weighted_samplers,
    ty: WeightedRandomSampler,
    label: "WeightedRandomSampler",
    lock_name: "weighted_sampler",
    insert: insert_weighted_sampler,
    with: with_weighted_sampler,
    with_mut: with_weighted_sampler_mut,
    remove: free_weighted_sampler,
}
