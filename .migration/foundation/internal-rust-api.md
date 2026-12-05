# Internal Rust Crate API Contract (`fire` Workspace)

All parallel worker subagents MUST conform strictly to these public types and function signatures so crates integrate cleanly with zero interface mismatch.

## 1. `fire-alloc` (`crates/fire-alloc`)
- `pub struct MemoryStatsSnapshot { pub active_bytes: usize, pub peak_active_bytes: usize, pub reserved_pooled_bytes: usize, pub alloc_calls: u64, pub pool_hits: u64 }`
- `pub struct MemoryTracker` (`new()`, `record_alloc(bytes, pool_hit)`, `record_free(bytes, cached_bytes)`, `record_pool_release(bytes)`, `reset_peak()`, `snapshot() -> MemoryStatsSnapshot`)
- `pub struct AlignedBuf` (64-byte aligned heap buffer; `new_zeroed(len: usize) -> FireResult<Self>`, `len(&self) -> usize`, `capacity(&self) -> usize`, `as_slice(&self) -> &[u8]`, `as_mut_slice(&mut self) -> &mut [u8]`)
- `pub struct CpuSlabPool` (`new() -> Arc<Self>`, `alloc_zeroed(self: &Arc<Self>, bytes: usize) -> FireResult<PooledCpuBuffer>`, `alloc_from_bytes(self: &Arc<Self>, data: &[u8]) -> FireResult<PooledCpuBuffer>`, `empty_cache(&self)`, `stats(&self) -> MemoryStatsSnapshot`, `reset_peak(&self)`)
- `pub struct PooledCpuBuffer` (RAII `Drop` returns backing `AlignedBuf` to `CpuSlabPool`; `len(&self) -> usize`, `as_slice(&self) -> &[u8]`, `as_mut_slice(&mut self) -> &mut [u8]`, `as_f32_slice(&self) -> &[f32]`, `as_f32_mut_slice(&mut self) -> &mut [f32]`, `as_i32_slice(&self) -> &[i32]`, `as_i8_slice(&self) -> &[i8]`)

## 2. `fire-backend` (`crates/fire-backend`)
### Public Enums & Telemetry
- `#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum UnaryOp { Neg, Abs, Exp, Log, Sqrt, Rsqrt, Silu, Gelu, Relu, Tanh, Sigmoid }`
- `#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum BinaryOp { Add, Sub, Mul, Div, Maximum, Minimum }`
- `#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum ReduceOp { Sum, Mean, Var, Max }`
- `#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum FusedStep { LoadInput(usize), AddConst(f32), MulConst(f32), Unary(UnaryOp), BinaryWithInput(BinaryOp, usize) }`
- `#[derive(Debug, Clone, Default)] pub struct BackendExecutionStats { pub cpu_ops: u64, pub igpu_ops: u64, pub meta_ops: u64, pub cpu_fallback_ops: u64, pub last_kernel_compile_us: u64, pub last_kernel_cache_hit: bool }`
- `pub fn execution_stats() -> BackendExecutionStats`
- `pub fn reset_execution_stats()`
- `pub fn igpu_is_available() -> bool`
- `pub fn device_name(device: Device) -> String`
- `pub fn memory_stats(device: Device) -> MemoryStatsSnapshot`
- `pub fn reset_peak_memory(device: Device)`
- `pub fn empty_cache(device: Device)`
- `pub fn clear_kernel_cache()` (clears both in-memory OpenCL kernel cache and `.fire_cache/opencl/` on disk for cold-compile benchmarking!)
- `pub fn synchronize(device: Device) -> FireResult<()>` (`clFinish` on `Device::Igpu`, no-op on `Cpu`/`Meta`)

### Public Storage Buffer & Kernel Dispatch
- `pub enum StorageBuffer { Cpu(PooledCpuBuffer), Igpu(IgpuBuffer), Meta { byte_len: usize } }`
  - Methods on `StorageBuffer`:
    - `pub fn alloc_zeroed(device: Device, byte_len: usize) -> FireResult<Self>`
    - `pub fn from_bytes(device: Device, bytes: &[u8]) -> FireResult<Self>`
    - `pub fn device(&self) -> Device`
    - `pub fn byte_len(&self) -> usize`
    - `pub fn copy_to_host_bytes(&self) -> FireResult<Vec<u8>>`
    - `pub fn copy_to_host_f32(&self) -> FireResult<Vec<f32>>`
    - `pub fn copy_to_host_i32(&self) -> FireResult<Vec<i32>>`
    - `pub fn copy_to_host_i8(&self) -> FireResult<Vec<i8>>`
    - `pub fn cpu_bytes(&self) -> FireResult<&[u8]>`
    - `pub fn cpu_bytes_mut(&mut self) -> FireResult<&mut [u8]>`
    - `pub fn write_from_host_bytes(&mut self, bytes: &[u8]) -> FireResult<()>`
- `pub struct TensorView<'a> { pub buf: &'a StorageBuffer, pub shape: &'a Shape, pub strides: &'a Strides, pub offset: usize, pub dtype: DType }`
- Kernel Dispatch Functions (all validate device/dtype, execute natively on `Cpu`, `Igpu`, or `Meta`, record `BackendExecutionStats`, and return `FireResult<StorageBuffer>`):
  - `pub fn materialize_contiguous(view: TensorView<'_>) -> FireResult<StorageBuffer>`
  - `pub fn run_unary(op: UnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer>`
  - `pub fn run_binary(op: BinaryOp, a: TensorView<'_>, b: TensorView<'_>, out_shape: &Shape) -> FireResult<StorageBuffer>`
  - `pub fn run_reduce(op: ReduceOp, x: TensorView<'_>, dim: usize, keepdim: bool) -> FireResult<(Shape, StorageBuffer)>`
  - `pub fn run_argmax(x: TensorView<'_>, dim: usize, keepdim: bool) -> FireResult<(Shape, StorageBuffer)>` (output dtype `DType::I32`)
  - `pub fn run_softmax(x: TensorView<'_>, dim: usize, log: bool) -> FireResult<StorageBuffer>`
  - `pub fn run_matmul(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)>`
  - `pub fn run_rms_norm(x: TensorView<'_>, weight: TensorView<'_>, eps: f32) -> FireResult<StorageBuffer>`
  - `pub fn run_layer_norm(x: TensorView<'_>, weight: TensorView<'_>, bias: TensorView<'_>, eps: f32) -> FireResult<StorageBuffer>`
  - `pub fn run_cross_entropy(logits: TensorView<'_>, targets: TensorView<'_>) -> FireResult<f32>` (chunked online softmax, `targets` is `DType::I32`)
  - `pub fn run_cross_entropy_backward(logits: TensorView<'_>, targets: TensorView<'_>, grad_loss: f32) -> FireResult<StorageBuffer>`
  - `pub fn run_sdpa(q: TensorView<'_>, k: TensorView<'_>, v: TensorView<'_>, is_causal: bool) -> FireResult<StorageBuffer>` (block-tiled Flash-style online softmax)
  - `pub fn run_embedding(weight: TensorView<'_>, indices: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)>` (`indices` is `DType::I32`)
  - `pub fn run_int8_linear(x: TensorView<'_>, w_q: TensorView<'_>, scales: TensorView<'_>, bias: Option<TensorView<'_>>) -> FireResult<(Shape, StorageBuffer)>`
  - `pub fn run_fused_pointwise(steps: &[FusedStep], inputs: &[TensorView<'_>], out_shape: &Shape, device: Device) -> FireResult<(StorageBuffer, u64, bool)>` (returns `(output_buf, compile_us, cache_hit)`; compiles/caches real OpenCL C shader on `Device::Igpu`!)
  - `pub fn precompile_fused_pointwise(steps: &[FusedStep], num_inputs: usize, device: Device) -> FireResult<(u64, bool)>` (compiles and caches the kernel before execution; returns `(compile_us, cache_hit)`)

## 3. `fire-tensor` (`crates/fire-tensor`)
- `pub struct Storage` (`storage_id(&self) -> u64`, `version(&self) -> usize`, `bump_version(&self) -> usize`, `device(&self) -> Device`, `byte_len(&self) -> usize`, `numel_for_dtype(&self, dtype: DType) -> usize`, `from_buffer(buf: StorageBuffer) -> Self`)
- `pub fn is_grad_enabled() -> bool`
- `pub struct NoGradGuard` (`new() -> Self`, restores on `Drop`)
- `pub fn no_grad<F, R>(f: F) -> R where F: FnOnce() -> R`
- `pub struct Tensor` (`Clone` is cheap `Arc` clone):
  - Factories: `from_f32(data: &[f32], shape: &[usize], device: Device) -> FireResult<Self>`, `from_i32(data: &[i32], shape: &[usize], device: Device) -> FireResult<Self>`, `from_i8(data: &[i8], shape: &[usize], device: Device) -> FireResult<Self>`, `from_bytes(bytes: &[u8], shape: &[usize], dtype: DType, device: Device) -> FireResult<Self>`, `zeros(shape: &[usize], dtype: DType, device: Device) -> FireResult<Self>`, `ones(shape: &[usize], dtype: DType, device: Device) -> FireResult<Self>`, `full(shape: &[usize], val: f32, device: Device) -> FireResult<Self>`, `randn(shape: &[usize], seed: u64, device: Device) -> FireResult<Self>`, `deterministic_sin(shape: &[usize], seed: f64, scale: f64, device: Device) -> FireResult<Self>`
  - Metadata: `id(&self) -> u64`, `shape(&self) -> &Shape`, `dims(&self) -> &[usize]`, `rank(&self) -> usize`, `numel(&self) -> usize`, `strides(&self) -> &Strides`, `storage_offset(&self) -> usize`, `storage_id(&self) -> u64`, `storage_numel(&self) -> usize`, `storage_version(&self) -> usize`, `is_view(&self) -> bool`, `is_contiguous(&self) -> bool`, `dtype(&self) -> DType`, `device(&self) -> Device`, `requires_grad(&self) -> bool`
  - Autograd & Mutation: `with_requires_grad(&self, req: bool) -> Self`, `detach(&self) -> Self`, `grad(&self) -> Option<Tensor>`, `set_grad(&self, g: Option<Tensor>)`, `zero_grad(&self)` (sets `.grad` to `None`), `backward(&self) -> FireResult<()>`, `add_scaled_(&self, other: &Tensor, alpha: f32) -> FireResult<()>` (in-place mutation bumping storage version!), `copy_from_f32_(&self, vals: &[f32]) -> FireResult<()>` (updates leaf storage in-place for optimizers)
  - Zero-Copy Views: `view(&self, shape: &[usize]) -> FireResult<Self>`, `reshape(&self, shape: &[usize]) -> FireResult<Self>`, `transpose(&self, dim0: isize, dim1: isize) -> FireResult<Self>`, `t(&self) -> FireResult<Self>`, `permute(&self, dims: &[usize]) -> FireResult<Self>`, `narrow(&self, dim: isize, start: usize, length: usize) -> FireResult<Self>`, `expand(&self, shape: &[usize]) -> FireResult<Self>`
  - Materialize & Transfer: `contiguous(&self) -> FireResult<Self>`, `to_device(&self, device: Device) -> FireResult<Self>`, `to_dtype(&self, dtype: DType) -> FireResult<Self>`, `to_f32_vec(&self) -> FireResult<Vec<f32>>`, `to_i32_vec(&self) -> FireResult<Vec<i32>>`, `to_i8_vec(&self) -> FireResult<Vec<i8>>`, `to_bytes(&self) -> FireResult<Vec<u8>>`, `item_f32(&self) -> FireResult<f32>`
  - Backend interop helper (for `fire-compile`): `pub fn with_view<F, R>(&self, f: F) -> FireResult<R> where F: FnOnce(TensorView<'_>) -> FireResult<R>`, `pub fn from_storage_buffer(buf: StorageBuffer, shape: Shape, dtype: DType) -> Self`
  - Differentiable Ops (methods on `Tensor`): `add`, `sub`, `mul`, `div`, `neg`, `abs`, `exp`, `log`, `sqrt`, `rsqrt`, `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `sum_dim(dim, keepdim)`, `mean_dim(dim, keepdim)`, `var_dim(dim, keepdim)`, `max_dim(dim, keepdim)`, `argmax_dim(dim, keepdim)`, `softmax(dim)`, `log_softmax(dim)`, `matmul(&other)`, `rms_norm(&weight, eps)`, `layer_norm(&weight, &bias, eps)`, `cross_entropy(&targets)`, `sdpa(k, v, is_causal)`, `embedding(&indices)` (where `self` is weight `[V, D]`)
- `pub mod checkpoint`: `pub fn checkpoint<F>(f: F, inputs: &[Tensor]) -> FireResult<Tensor> where F: Fn(&[Tensor]) -> FireResult<Tensor> + Send + Sync + 'static`

## 4. `fire-compile` (`crates/fire-compile`)
- `pub type ValueId = usize;`
- `pub struct GraphBuilder` (`new()`, `input(shape: Shape, dtype: DType) -> ValueId`, `unary(op: UnaryOp, x: ValueId) -> ValueId`, `binary(op: BinaryOp, a: ValueId, b: ValueId) -> FireResult<ValueId>`, `matmul(a: ValueId, b: ValueId) -> FireResult<ValueId>`, `rms_norm(x: ValueId, weight: ValueId, eps: f32) -> FireResult<ValueId>`, `softmax(x: ValueId, dim: isize) -> FireResult<ValueId>`, `finish(self, output: ValueId) -> FireResult<IrGraph>`)
- `pub struct MemoryPlanStats { pub num_ssa_intermediates: usize, pub num_allocated_slots: usize, pub unplanned_bytes: usize, pub planned_peak_bytes: usize, pub bytes_saved_pct: f64 }`
- `pub struct CompileReport { pub compile_phase_ms: f64, pub kernel_compile_ms: f64, pub kernel_cache_hit: bool, pub fused_groups: usize, pub memory_plan: MemoryPlanStats, pub device: Device }`
- `pub struct CompiledGraph` (`compile(graph: IrGraph, device: Device) -> FireResult<Self>`, `report(&self) -> &CompileReport`, `run(&self, inputs: &[&Tensor]) -> FireResult<Tensor>`)

## 5. `fire-nn` (`crates/fire-nn`)
- `pub trait Module { fn forward(&self, x: &Tensor) -> FireResult<Tensor>; fn parameters(&self) -> Vec<Tensor>; fn named_parameters(&self) -> Vec<(String, Tensor)>; }`
- `pub struct Linear` (`new(in_f, out_f, bias: bool, seed: u64, device: Device) -> FireResult<Self>`, `from_tensors(weight: Tensor, bias: Option<Tensor>) -> FireResult<Self>`, `weight(&self) -> &Tensor`, `bias(&self) -> Option<&Tensor>`, `to_device(&self, dev: Device) -> FireResult<Self>`)
- `pub struct Int8Linear` (`quantize_from_linear(linear: &Linear) -> FireResult<Self>`, `weight_bytes(&self) -> usize`, `forward(&self, x: &Tensor) -> FireResult<Tensor>`, `to_device(&self, dev: Device) -> FireResult<Self>`)
- `pub struct RMSNorm` (`new(dim, eps, device) -> FireResult<Self>`, `from_weight(weight: Tensor, eps: f32) -> FireResult<Self>`)
- `pub struct LayerNorm` (`new(dim, eps, device) -> FireResult<Self>`, `from_tensors(weight: Tensor, bias: Tensor, eps: f32) -> FireResult<Self>`)
- `pub struct Embedding` (`new(vocab, dim, seed, device) -> FireResult<Self>`, `from_weight(weight: Tensor) -> FireResult<Self>`, `forward_indices(&self, indices: &Tensor) -> FireResult<Tensor>`)
- `pub struct CausalSelfAttention` (`new(dim, n_heads, seed, device) -> FireResult<Self>`, `forward(&self, x: &Tensor) -> FireResult<Tensor>`, `parameters(&self) -> Vec<Tensor>`)
- `pub mod safetensors`: `save_safetensors(path: &std::path::Path, tensors: &[(&str, &Tensor)]) -> FireResult<()>`, `load_safetensors(path: &std::path::Path, device: Device) -> FireResult<std::collections::BTreeMap<String, Tensor>>`

## 6. `fire-optim` (`crates/fire-optim`)
- `pub struct AdamWConfig { pub lr: f32, pub beta1: f32, pub beta2: f32, pub eps: f32, pub weight_decay: f32 }`
- `pub struct AdamW` (`new(params: Vec<Tensor>, cfg: AdamWConfig) -> Self`, `step(&mut self) -> FireResult<()>`, `zero_grad(&self)`, `state_bytes(&self) -> usize`, `set_lr(&mut self, lr: f32)`)
- `pub struct AdamW8bit` (`new(params: Vec<Tensor>, cfg: AdamWConfig) -> Self`, `step(&mut self) -> FireResult<()>`, `zero_grad(&self)`, `state_bytes(&self) -> usize`)
- `pub struct Sgd` (`new(params: Vec<Tensor>, lr: f32, momentum: f32, weight_decay: f32) -> Self`, `step(&mut self) -> FireResult<()>`, `zero_grad(&self)`)
- `pub struct WarmupCosineScheduler` (`new(base_lr, min_lr, warmup_steps, total_steps)`, `lr_at(&self, step: usize) -> f32`)
- `pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> FireResult<f32>`
