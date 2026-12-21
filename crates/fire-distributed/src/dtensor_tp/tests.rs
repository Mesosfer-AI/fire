use std::sync::Arc;
use std::thread;

use fire_nn::Module;
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use super::mesh_dtensor::all_gather_along_dim;
use super::tensor_seq_parallel::linear_matmul_nd;
use super::*;
use crate::collectives::all_reduce;
use crate::group::{DistBackend, DistReduceOp, ProcessGroup};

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
fn device_mesh_2d_orthogonal_groups_and_dtensor_redistribute_inproc_and_tcp() -> FireResult<()> {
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
            let dp_val = Tensor::from_f32(&[(mesh.rank() + 1) as f32], &[1], Device::Cpu).unwrap();
            all_reduce(
                mesh.dim_group(0).unwrap(),
                &dp_val,
                DistReduceOp::Sum,
                false,
            )
            .unwrap();
            let tp_val = Tensor::from_f32(&[(mesh.rank() + 1) as f32], &[1], Device::Cpu).unwrap();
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
            let small_g = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu).unwrap();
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
        for (r, (coord, dp_sum, tp_sum, full_swapped, small_full)) in results.iter().enumerate() {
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
                DTensor::from_local(odd, mesh, vec![Placement::Replicate, Placement::Replicate]),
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
            let w5 = Tensor::from_f32(&[rf * 10.0 + 1.0, rf * 10.0 + 2.0], &[1, 2], Device::Cpu)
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
fn sequence_parallel_rmsnorm_and_layernorm_match_single_rank_inproc_and_tcp() -> FireResult<()> {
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
                SequenceParallelRMSNorm::from_weight(w_rms.clone(), eps, Arc::clone(&pg)).unwrap();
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

    let mut col = ColwiseParallelLinear::new(4, 6, true, 11, Device::Cpu, Arc::clone(&pg), true)?;
    let frozen_b = Tensor::zeros(&[4], DType::F32, Device::Cpu)?.with_requires_grad(false);
    let row_w =
        Tensor::deterministic_sin(&[4, 6], 12.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let mut row =
        RowwiseParallelLinear::from_full_tensors(&row_w, Some(&frozen_b), Arc::clone(&pg), false)?;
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

    let x64 = Tensor::deterministic_sin(&[2, 4], 15.0, 0.5, Device::Cpu)?.to_dtype(DType::F64)?;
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
