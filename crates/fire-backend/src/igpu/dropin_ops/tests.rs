use fire_types::{DType, Device, Shape, Strides};

use crate::dispatch_dropin::{run_isclose, run_segment_reduce, SegmentReduceMode};
use crate::{execution_stats, igpu_is_available, StorageBuffer, TensorView};

fn make_u64_buf(dev: Device, vals: &[u64]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes).expect("alloc u64 buf")
}

fn make_i64_buf(dev: Device, vals: &[i64]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes).expect("alloc i64 buf")
}

fn make_f32_buf(dev: Device, vals: &[f32]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes).expect("alloc f32 buf")
}

fn view<'a>(
    buf: &'a StorageBuffer,
    shape: &'a Shape,
    strides: &'a Strides,
    dtype: DType,
) -> TensorView<'a> {
    TensorView {
        buf,
        shape,
        strides,
        offset: 0,
        dtype,
    }
}

#[test]
fn igpu_isclose_u64_and_mixed_int_matches_cpu_zero_fallback() {
    if !igpu_is_available() {
        return;
    }
    let stats_before = execution_stats();
    let fb_before = stats_before.cpu_fallback_ops;
    let igpu_before = stats_before.igpu_ops;

    let s1 = Shape::new(&[1]);
    let st1 = Strides::contiguous(&s1);

    // 1. U64([16_777_216]) vs U64([16_777_217]) with rtol=0.0, atol=0.5 -> [false]
    for (a_vals, b_vals, rtol, atol, expected) in [
        (
            vec![16_777_216u64],
            vec![16_777_217u64],
            0.0,
            0.5,
            vec![false],
        ),
        (
            vec![1_000_000_000u64],
            vec![1_000_000_030u64],
            0.0,
            1.0,
            vec![false],
        ),
        (
            vec![1_000_000_000u64],
            vec![1_000_000_030u64],
            0.0,
            30.0,
            vec![true],
        ),
        (vec![u64::MAX], vec![u64::MAX - 1], 0.0, 0.5, vec![false]),
        (vec![u64::MAX], vec![u64::MAX - 1], 0.0, 1.0, vec![true]),
    ] {
        let ca = make_u64_buf(Device::Cpu, &a_vals);
        let cb = make_u64_buf(Device::Cpu, &b_vals);
        let cpu_out = run_isclose(
            view(&ca, &s1, &st1, DType::U64),
            view(&cb, &s1, &st1, DType::U64),
            &s1,
            rtol,
            atol,
            false,
        )
        .expect("cpu isclose u64")
        .copy_to_host_bool()
        .expect("cpu bool");

        let ga = make_u64_buf(Device::Igpu, &a_vals);
        let gb = make_u64_buf(Device::Igpu, &b_vals);
        let gpu_out = run_isclose(
            view(&ga, &s1, &st1, DType::U64),
            view(&gb, &s1, &st1, DType::U64),
            &s1,
            rtol,
            atol,
            false,
        )
        .expect("igpu isclose u64")
        .copy_to_host_bool()
        .expect("igpu bool");

        assert_eq!(cpu_out, expected);
        assert_eq!(gpu_out, cpu_out);
    }

    // 2. Mixed U64 vs I64 (both orders, positive/negative, >2^24, u64::MAX vs -1)
    let s5 = Shape::new(&[5]);
    let st5 = Strides::contiguous(&s5);
    let u_vals = [16_777_216u64, 16_777_216u64, 0u64, 10u64, u64::MAX];
    let i_vals = [16_777_217i64, 16_777_216i64, 0i64, -5i64, -1i64];
    for (rtol, atol) in [(0.0, 0.0), (0.0, 15.0), (0.0, 14.0), (1.0, 1.0)] {
        let cu = make_u64_buf(Device::Cpu, &u_vals);
        let ci = make_i64_buf(Device::Cpu, &i_vals);
        let gu = make_u64_buf(Device::Igpu, &u_vals);
        let gi = make_i64_buf(Device::Igpu, &i_vals);

        let cpu_ui = run_isclose(
            view(&cu, &s5, &st5, DType::U64),
            view(&ci, &s5, &st5, DType::I64),
            &s5,
            rtol,
            atol,
            false,
        )
        .expect("cpu isclose u64/i64")
        .copy_to_host_bool()
        .expect("cpu bool");
        let gpu_ui = run_isclose(
            view(&gu, &s5, &st5, DType::U64),
            view(&gi, &s5, &st5, DType::I64),
            &s5,
            rtol,
            atol,
            false,
        )
        .expect("igpu isclose u64/i64")
        .copy_to_host_bool()
        .expect("igpu bool");
        assert_eq!(
            gpu_ui, cpu_ui,
            "u64 vs i64 mismatch rtol={rtol} atol={atol}"
        );

        let cpu_iu = run_isclose(
            view(&ci, &s5, &st5, DType::I64),
            view(&cu, &s5, &st5, DType::U64),
            &s5,
            rtol,
            atol,
            false,
        )
        .expect("cpu isclose i64/u64")
        .copy_to_host_bool()
        .expect("cpu bool");
        let gpu_iu = run_isclose(
            view(&gi, &s5, &st5, DType::I64),
            view(&gu, &s5, &st5, DType::U64),
            &s5,
            rtol,
            atol,
            false,
        )
        .expect("igpu isclose i64/u64")
        .copy_to_host_bool()
        .expect("igpu bool");
        assert_eq!(
            gpu_iu, cpu_iu,
            "i64 vs u64 mismatch rtol={rtol} atol={atol}"
        );
    }

    // Exact check for mixed U64([16_777_216]) vs I64([16_777_217]) with rtol=0, atol=0
    let gu1 = make_u64_buf(Device::Igpu, &[16_777_216u64]);
    let gi1 = make_i64_buf(Device::Igpu, &[16_777_217i64]);
    let mixed_eq0 = run_isclose(
        view(&gu1, &s1, &st1, DType::U64),
        view(&gi1, &s1, &st1, DType::I64),
        &s1,
        0.0,
        0.0,
        false,
    )
    .expect("igpu mixed u64/i64 rtol=0 atol=0")
    .copy_to_host_bool()
    .expect("bool");
    assert_eq!(mixed_eq0, vec![false]);

    // 65-bit diff edge case: u64::MAX vs -1i64 (exact diff = 2^64)
    let gu_max = make_u64_buf(Device::Igpu, &[u64::MAX]);
    let gi_m1 = make_i64_buf(Device::Igpu, &[-1i64]);
    let diff_2p64_too_small = run_isclose(
        view(&gu_max, &s1, &st1, DType::U64),
        view(&gi_m1, &s1, &st1, DType::I64),
        &s1,
        0.0,
        1e10,
        false,
    )
    .expect("igpu u64::MAX vs -1 atol=1e10")
    .copy_to_host_bool()
    .expect("bool");
    assert_eq!(diff_2p64_too_small, vec![false]);

    let diff_2p64_exact = run_isclose(
        view(&gu_max, &s1, &st1, DType::U64),
        view(&gi_m1, &s1, &st1, DType::I64),
        &s1,
        0.0,
        18_446_744_073_709_551_616.0,
        false,
    )
    .expect("igpu u64::MAX vs -1 atol=2^64")
    .copy_to_host_bool()
    .expect("bool");
    assert_eq!(diff_2p64_exact, vec![true]);

    // Broadcasted U64 vs F32 smoke parity
    let s2 = Shape::new(&[2]);
    let st2 = Strides::contiguous(&s2);
    let gu_b = make_u64_buf(Device::Igpu, &[10u64, 20u64]);
    let gf_b = make_f32_buf(Device::Igpu, &[10.5f32]);
    let uf_out = run_isclose(
        view(&gu_b, &s2, &st2, DType::U64),
        view(&gf_b, &s1, &st1, DType::F32),
        &s2,
        0.0,
        0.5,
        false,
    )
    .expect("igpu u64/f32 bcast")
    .copy_to_host_bool()
    .expect("bool");
    assert_eq!(uf_out, vec![true, false]);

    // Empty-input U64 segment_reduce (Min -> u64::MAX) without wasted alloc_zeroed
    let s0 = Shape::new(&[0]);
    let st0 = Strides::contiguous(&s0);
    let empty_u64 = make_u64_buf(Device::Igpu, &[]);
    let (out_sh, seg_out) = run_segment_reduce(
        view(&empty_u64, &s0, &st0, DType::U64),
        &[0, 0],
        0,
        SegmentReduceMode::Min,
        None,
    )
    .expect("empty u64 segment_reduce min");
    assert_eq!(out_sh.dims(), &[2]);
    let seg_bytes = seg_out.copy_to_host_bytes().expect("read seg bytes");
    let seg_vals: Vec<u64> = seg_bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect();
    assert_eq!(seg_vals, vec![u64::MAX, u64::MAX]);

    let stats_after = execution_stats();
    assert!(
        stats_after.igpu_ops > igpu_before,
        "expected live OpenCL iGPU kernel executions"
    );
    assert_eq!(
        stats_after.cpu_fallback_ops - fb_before,
        0,
        "iGPU U64 isclose and segment_reduce must incur zero CPU fallbacks"
    );
}
