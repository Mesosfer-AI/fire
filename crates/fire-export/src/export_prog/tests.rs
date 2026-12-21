use std::fs;

use fire_backend::{BinaryOp, UnaryOp};
use fire_compile::{GraphBuilder, SymDim};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, Shape};

use super::{export_program, DimConstraint, ExportedProgram, TensorSpec};

fn build_linear_relu_program() -> ExportedProgram {
    let mut gb = GraphBuilder::new();
    let x = gb.input(Shape::new(&[2, 4]), DType::F32);
    let w = gb.input(Shape::new(&[4, 3]), DType::F32);
    let b = gb.input(Shape::new(&[3]), DType::F32);
    let mm = gb.matmul(x, w).expect("matmul");
    let add = gb.binary(BinaryOp::Add, mm, b).expect("add");
    let act = gb.unary(UnaryOp::Relu, add);
    let graph = gb.finish(act).expect("finish");

    // Weight [4, 3] and bias [3]
    let w_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let b_data = vec![0.5f32, -0.25, 1.0];
    let weight = Tensor::from_f32(&w_data, &[4, 3], Device::Cpu).expect("weight");
    let bias = Tensor::from_f32(&b_data, &[3], Device::Cpu).expect("bias");

    let specs = vec![TensorSpec {
        name: "x".to_string(),
        shape: vec![SymDim::Symbolic("B".to_string()), SymDim::Static(4)],
        dtype: DType::F32,
    }];
    let constraints = vec![DimConstraint {
        input_index: 0,
        dim: 0,
        name: "B".to_string(),
        min: 1,
        max: 8,
    }];

    ExportedProgram::export_program(
        graph,
        vec![("weight".to_string(), weight), ("bias".to_string(), bias)],
        specs,
        constraints,
    )
    .expect("export linear relu")
}

#[test]
fn dynamic_batch_execution_and_constraint_validation() {
    let prog = build_linear_relu_program();
    assert_eq!(
        prog.output_specs()[0].shape,
        vec![SymDim::Symbolic("B".to_string()), SymDim::Static(3)]
    );

    // Execute with dynamic batch B=3 (exported from example B=2).
    let x_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 - 2.0).collect();
    let x = Tensor::from_f32(&x_data, &[3, 4], Device::Cpu).expect("x [3,4]");
    let bindings = prog
        .validate_inputs(std::slice::from_ref(&x))
        .expect("valid [3,4]");
    assert_eq!(bindings.get("B"), Some(&3));

    let outs = prog.run(std::slice::from_ref(&x)).expect("run [3,4]");
    assert_eq!(outs.len(), 1);
    assert_eq!(outs[0].dims(), &[3, 3]);

    // Verify numerical exactness against eager Fire Tensor execution.
    let eager = x
        .matmul(&prog.params[0])
        .expect("eager mm")
        .add(&prog.params[1])
        .expect("eager add")
        .relu()
        .expect("eager relu");
    let got = outs[0].to_f32_vec().expect("got");
    let expected = eager.to_f32_vec().expect("expected");
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-5, "mismatch: {a} vs {b}");
    }

    // Reject batch B=9 outside constraint [1..=8] with InvalidArgument.
    let x_too_big = Tensor::zeros(&[9, 4], DType::F32, Device::Cpu).expect("x [9,4]");
    let err = prog
        .validate_inputs(&[x_too_big])
        .expect_err("B=9 must fail constraint");
    assert!(matches!(err, FireError::InvalidArgument(_)));

    // Reject static dim mismatch [3, 5] with ShapeMismatch.
    let x_bad_feat = Tensor::zeros(&[3, 5], DType::F32, Device::Cpu).expect("x [3,5]");
    let err = prog
        .validate_inputs(&[x_bad_feat])
        .expect_err("feat=5 must fail static dim");
    assert!(matches!(err, FireError::ShapeMismatch(_)));

    // Reject wrong rank [3, 4, 1] with ShapeMismatch.
    let x_bad_rank = Tensor::zeros(&[3, 4, 1], DType::F32, Device::Cpu).expect("x [3,4,1]");
    let err = prog
        .validate_inputs(&[x_bad_rank])
        .expect_err("rank=3 must fail");
    assert!(matches!(err, FireError::ShapeMismatch(_)));

    // Reject wrong dtype with DTypeMismatch.
    let x_bad_dtype = Tensor::zeros(&[3, 4], DType::I32, Device::Cpu).expect("x i32");
    let err = prog
        .validate_inputs(&[x_bad_dtype])
        .expect_err("i32 must fail");
    assert!(matches!(err, FireError::DTypeMismatch(_)));
}

#[test]
fn bundle_save_and_load_roundtrip_preserves_dynamic_execution() {
    let prog = build_linear_relu_program();
    let bundle_dir =
        std::env::temp_dir().join(format!("fire_export_bundle_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&bundle_dir);

    prog.save_bundle(&bundle_dir).expect("save bundle");
    assert!(bundle_dir.join("program.json").is_file());
    assert!(bundle_dir.join("weights.safetensors").is_file());

    let reloaded = ExportedProgram::load_bundle(&bundle_dir).expect("load bundle");
    assert_eq!(reloaded.param_names, prog.param_names);
    assert_eq!(reloaded.user_input_specs, prog.user_input_specs);
    assert_eq!(reloaded.output_specs, prog.output_specs);
    assert_eq!(reloaded.constraints, prog.constraints);

    let x_data: Vec<f32> = (0..20).map(|i| (i as f32) * 0.1 - 0.5).collect();
    let x = Tensor::from_f32(&x_data, &[5, 4], Device::Cpu).expect("x [5,4]");

    let orig_out = prog.run(std::slice::from_ref(&x)).expect("orig run")[0]
        .to_f32_vec()
        .expect("orig vec");
    let reload_out = reloaded.run(&[x]).expect("reloaded run")[0]
        .to_f32_vec()
        .expect("reload vec");
    assert_eq!(orig_out.len(), reload_out.len());
    for (a, b) in orig_out.iter().zip(&reload_out) {
        assert!((a - b).abs() < 1e-6);
    }

    // Constraint enforcement persists after reload.
    let too_big = Tensor::zeros(&[9, 4], DType::F32, Device::Cpu).expect("too big");
    assert!(matches!(
        reloaded.run(&[too_big]),
        Err(FireError::InvalidArgument(_))
    ));

    let _ = fs::remove_dir_all(&bundle_dir);
}

#[test]
fn rejects_invalid_constraint_ranges_and_cross_input_symbol_mismatch() {
    let mut gb = GraphBuilder::new();
    let a = gb.input(Shape::new(&[2, 4]), DType::F32);
    let b = gb.input(Shape::new(&[2, 4]), DType::F32);
    let sum = gb.binary(BinaryOp::Add, a, b).expect("add");
    let graph = gb.finish(sum).expect("finish");

    let specs = vec![
        TensorSpec {
            name: "a".to_string(),
            shape: vec![SymDim::Symbolic("B".to_string()), SymDim::Static(4)],
            dtype: DType::F32,
        },
        TensorSpec {
            name: "b".to_string(),
            shape: vec![SymDim::Symbolic("B".to_string()), SymDim::Static(4)],
            dtype: DType::F32,
        },
    ];

    // min > max must fail at export time.
    let bad_range = vec![DimConstraint {
        input_index: 0,
        dim: 0,
        name: "B".to_string(),
        min: 8,
        max: 2,
    }];
    assert!(matches!(
        export_program(graph.clone(), Vec::new(), specs.clone(), bad_range),
        Err(FireError::InvalidArgument(_))
    ));

    // dim >= rank must fail at export time.
    let bad_dim = vec![DimConstraint {
        input_index: 0,
        dim: 2,
        name: "B".to_string(),
        min: 1,
        max: 8,
    }];
    assert!(matches!(
        export_program(graph.clone(), Vec::new(), specs.clone(), bad_dim),
        Err(FireError::InvalidArgument(_))
    ));

    // Valid export rejects mismatched runtime B across inputs a and b.
    let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("valid export");
    let ta = Tensor::zeros(&[3, 4], DType::F32, Device::Cpu).expect("ta");
    let tb = Tensor::zeros(&[5, 4], DType::F32, Device::Cpu).expect("tb");
    assert!(matches!(
        prog.validate_inputs(&[ta, tb]),
        Err(FireError::ShapeMismatch(_))
    ));
}

#[test]
fn slice_squeeze_and_cat_preserve_symbolic_specs_and_clamping() {
    // 1. Clamped & empty Slice on static dim.
    let mut gb = GraphBuilder::new();
    let x = gb.input(Shape::new(&[2, 6]), DType::F32);
    let sl_clamped = gb.slice(x, 1, 2, 100, 2).expect("clamped slice");
    let sl_empty = gb.slice(x, 1, 5, 2, 1).expect("empty slice");
    let graph = gb.finish_multi(vec![sl_clamped, sl_empty]).expect("finish");
    let prog = export_program(
        graph,
        Vec::new(),
        vec![TensorSpec {
            name: "x".into(),
            shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(6)],
            dtype: DType::F32,
        }],
        Vec::new(),
    )
    .expect("export slice");
    assert_eq!(
        prog.output_specs()[0].shape,
        vec![SymDim::Symbolic("B".into()), SymDim::Static(2)]
    );
    assert_eq!(
        prog.output_specs()[1].shape,
        vec![SymDim::Symbolic("B".into()), SymDim::Static(0)]
    );

    // 2. Squeeze keeps SymDim::Symbolic("B") even when trace example has B = 1,
    //    and only drops SymDim::Static(1).
    let mut gb_sq = GraphBuilder::new();
    let xs = gb_sq.input(Shape::new(&[1, 1, 4]), DType::F32);
    let sq_all = gb_sq.squeeze(xs, None).expect("squeeze all");
    let sq_sym = gb_sq.squeeze(xs, Some(0)).expect("squeeze sym");
    let sq_stat = gb_sq.squeeze(xs, Some(1)).expect("squeeze static 1");
    let g_sq = gb_sq
        .finish_multi(vec![sq_all, sq_sym, sq_stat])
        .expect("finish sq");
    let prog_sq = export_program(
        g_sq,
        Vec::new(),
        vec![TensorSpec {
            name: "xs".into(),
            shape: vec![
                SymDim::Symbolic("B".into()),
                SymDim::Static(1),
                SymDim::Static(4),
            ],
            dtype: DType::F32,
        }],
        Vec::new(),
    )
    .expect("export squeeze");
    assert_eq!(
        prog_sq.output_specs()[0].shape,
        vec![SymDim::Symbolic("B".into()), SymDim::Static(4)]
    );
    assert_eq!(
        prog_sq.output_specs()[1].shape,
        vec![
            SymDim::Symbolic("B".into()),
            SymDim::Static(1),
            SymDim::Static(4),
        ]
    );
    assert_eq!(
        prog_sq.output_specs()[2].shape,
        vec![SymDim::Symbolic("B".into()), SymDim::Static(4)]
    );

    // 3. Cat merges non-cat dims across ALL inputs, preferring Symbolic over Static.
    let mut gb_cat = GraphBuilder::new();
    let a = gb_cat.input(Shape::new(&[2, 3]), DType::F32);
    let b = gb_cat.input(Shape::new(&[2, 4]), DType::F32);
    let c = gb_cat.cat(vec![a, b], 1).expect("cat");
    let g_cat = gb_cat.finish(c).expect("finish cat");
    let prog_cat = export_program(
        g_cat,
        Vec::new(),
        vec![
            TensorSpec {
                name: "a".into(),
                shape: vec![SymDim::Static(2), SymDim::Static(3)],
                dtype: DType::F32,
            },
            TensorSpec {
                name: "b".into(),
                shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(4)],
                dtype: DType::F32,
            },
        ],
        Vec::new(),
    )
    .expect("export cat");
    assert_eq!(
        prog_cat.output_specs()[0].shape,
        vec![SymDim::Symbolic("B".into()), SymDim::Static(7)]
    );
}
