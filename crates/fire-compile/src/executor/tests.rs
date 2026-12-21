use fire_tensor::Tensor;
use fire_types::{DType, Device};

use super::CompiledGraph;
use crate::ir::GraphBuilder;

#[test]
fn compiled_addcmul_promotes_mixed_f16_and_f32_operands() {
    let inp_f16 = Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0, -0.5, 2.0], &[2, 3], Device::Cpu)
        .expect("inp_f32")
        .to_dtype(DType::F16)
        .expect("inp_f16");
    let t1_f32 = Tensor::from_f32(&[2.0, -1.5], &[2, 1], Device::Cpu).expect("t1_f32");
    let t2_f32 = Tensor::from_f32(&[0.5, 1.5, -2.0], &[1, 3], Device::Cpu).expect("t2_f32");

    let mut gb = GraphBuilder::new();
    let i0 = gb.input(inp_f16.shape().clone(), DType::F16);
    let i1 = gb.input(t1_f32.shape().clone(), DType::F32);
    let i2 = gb.input(t2_f32.shape().clone(), DType::F32);
    let out_id = gb.addcmul(i0, i1, i2, 0.75).expect("ir addcmul");
    let graph = gb.finish(out_id).expect("finish");

    let compiled = CompiledGraph::compile(graph, Device::Cpu).expect("compile");
    let got = compiled
        .run(&[&inp_f16, &t1_f32, &t2_f32])
        .expect("run mixed addcmul");
    assert_eq!(got.dtype(), DType::F32);
    assert_eq!(got.dims(), &[2, 3]);

    let expected = inp_f16
        .to_dtype(DType::F32)
        .expect("cast inp")
        .addcmul(&t1_f32, &t2_f32, 0.75)
        .expect("eager addcmul");
    let got_v = got.to_f32_vec().expect("got vec");
    let exp_v = expected.to_f32_vec().expect("exp vec");
    assert_eq!(got_v.len(), exp_v.len());
    for (a, b) in got_v.iter().zip(&exp_v) {
        assert!((a - b).abs() < 1e-5, "mismatch: {a} vs {b}");
    }
}
