use fire_backend::{run_matmul_nd, StorageBuffer, TensorView};
use fire_types::{DType, Device, Shape, Strides};
use std::{hint::black_box, time::Instant};

fn matmul(name: &str, dims_a: &[usize], dims_b: &[usize]) {
    let a = Shape::new(dims_a);
    let b = Shape::new(dims_b);
    let sa = Strides::contiguous(&a);
    let sb = Strides::contiguous(&b);
    let create = |shape: &Shape| {
        let bytes: Vec<_> = (0..shape.numel())
            .flat_map(|i| ((i % 37) as f32 / 37.0 - 0.5).to_le_bytes())
            .collect();
        StorageBuffer::from_bytes(Device::Cpu, &bytes).unwrap()
    };
    let va = create(&a);
    let vb = create(&b);
    let a = TensorView {
        buf: &va,
        shape: &a,
        strides: &sa,
        offset: 0,
        dtype: DType::F32,
    };
    let b = TensorView {
        buf: &vb,
        shape: &b,
        strides: &sb,
        offset: 0,
        dtype: DType::F32,
    };
    let run = || {
        black_box(run_matmul_nd(a, b).unwrap());
    };
    for _ in 0..10 {
        run();
    }
    let mut values: Vec<f64> = (0..31)
        .map(|_| {
            let now = Instant::now();
            run();
            now.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    values.sort_by(f64::total_cmp);
    println!("{name}: {:.3} ms", values[15]);
}

fn main() {
    println!(
        "available CPUs: {:?}, mode: {:?}",
        std::thread::available_parallelism(),
        std::env::var("FIRE_CPU_GEMM_WORKERS")
    );
    matmul("rank2 medium", &[128, 384], &[384, 384]);
    matmul("rank2 small", &[32, 128], &[128, 128]);
    matmul("broadcast ND", &[2, 1, 32, 128], &[1, 4, 128, 128]);
}
