use std::fs;

use fire_backend::{BinaryOp, ReduceOp, UnaryOp};
use fire_compile::{optimize_graph, GraphBuilder, IrOp, IrPadMode, SymDim};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, Shape};

use crate::export_prog::{export_program, DimConstraint, TensorSpec};
use crate::proto_wire::{ProtoField, ProtoReader};

use super::{
    dtype_to_onnx_elem_type, export_onnx_bytes, export_onnx_file, inspect_onnx_bytes,
    DEFAULT_ONNX_OPSET, ONNX_IR_VERSION,
};

#[test]
fn export_mlp_and_inspect_onnx_structure() {
    let mut gb = GraphBuilder::new();
    let x = gb.input(Shape::new(&[2, 4]), DType::F32);
    let w1 = gb.input(Shape::new(&[4, 6]), DType::F32);
    let b1 = gb.input(Shape::new(&[6]), DType::F32);
    let ln_w = gb.input(Shape::new(&[6]), DType::F32);
    let ln_b = gb.input(Shape::new(&[6]), DType::F32);

    let mm = gb.matmul(x, w1).expect("mm");
    let add = gb.binary(BinaryOp::Add, mm, b1).expect("add");
    let act = gb.unary(UnaryOp::Relu, add);
    let ln = gb.layer_norm(act, ln_w, ln_b, 1e-5).expect("ln");
    let sm = gb.softmax(ln, -1).expect("sm");
    let graph = gb.finish(sm).expect("finish");

    // Run optimizer too so `MatmulEpilogue` lowering is exercised!
    let (opt_graph, _) = optimize_graph(graph);

    let params = vec![
        (
            "fc.weight".to_string(),
            Tensor::ones(&[4, 6], DType::F32, Device::Cpu).expect("w1"),
        ),
        (
            "fc.bias".to_string(),
            Tensor::zeros(&[6], DType::F32, Device::Cpu).expect("b1"),
        ),
        (
            "ln.weight".to_string(),
            Tensor::ones(&[6], DType::F32, Device::Cpu).expect("ln_w"),
        ),
        (
            "ln.bias".to_string(),
            Tensor::zeros(&[6], DType::F32, Device::Cpu).expect("ln_b"),
        ),
    ];

    let user_specs = vec![TensorSpec {
        name: "input_x".to_string(),
        shape: vec![SymDim::Symbolic("B".to_string()), SymDim::Static(4)],
        dtype: DType::F32,
    }];
    let constraints = vec![DimConstraint {
        input_index: 0,
        dim: 0,
        name: "B".to_string(),
        min: 1,
        max: 16,
    }];

    let prog = export_program(opt_graph, params, user_specs, constraints).expect("export");
    let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("export onnx");

    let summary = inspect_onnx_bytes(&bytes).expect("inspect onnx");
    assert_eq!(summary.ir_version, ONNX_IR_VERSION);
    assert_eq!(summary.producer_name, "fire");
    assert_eq!(summary.opset_version, 18);
    assert_eq!(summary.graph_name, "fire_exported_graph");
    assert_eq!(summary.num_initializers, 4);
    assert_eq!(summary.input_names, vec!["input_x"]);
    assert_eq!(summary.output_names, vec!["output_0"]);
    assert_eq!(
        summary.op_types,
        vec!["MatMul", "Add", "Relu", "LayerNormalization", "Softmax"]
    );
    assert_eq!(summary.num_nodes, 5);

    // Verify symbolic dim_param `"B"` is encoded directly in GraphProto.input's TensorShapeProto.
    assert!(
        bytes.windows(7).any(|w| w == b"input_x"),
        "input name missing in protobuf bytes"
    );
    let mut found_dim_param_b = false;
    let mut mr = ProtoReader::new(&bytes);
    while let Some((mf, mv)) = mr.next_field().expect("model field") {
        if mf == 7 {
            let mut gr = mv.as_submessage().expect("graph");
            while let Some((gf, gv)) = gr.next_field().expect("graph field") {
                if gf == 11 {
                    let mut vr = gv.as_submessage().expect("value_info");
                    while let Some((vf, vv)) = vr.next_field().expect("vi field") {
                        if vf == 2 {
                            let mut tr = vv.as_submessage().expect("type_proto");
                            while let Some((tf, tv)) = tr.next_field().expect("tp field") {
                                if tf == 1 {
                                    let mut ttr = tv.as_submessage().expect("tensor_type");
                                    while let Some((ttf, ttv)) = ttr.next_field().expect("tt field")
                                    {
                                        if ttf == 2 {
                                            let mut sr = ttv.as_submessage().expect("shape");
                                            while let Some((sf, sv)) =
                                                sr.next_field().expect("shape field")
                                            {
                                                if sf == 1 {
                                                    let mut dr = sv.as_submessage().expect("dim");
                                                    while let Some((df, dv)) =
                                                        dr.next_field().expect("dim field")
                                                    {
                                                        if df == 2
                                                            && dv.as_str().expect("dim_param")
                                                                == "B"
                                                        {
                                                            found_dim_param_b = true;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        found_dim_param_b,
        "expected symbolic dim_param 'B' in ONNX input shape"
    );

    let path =
        std::env::temp_dir().join(format!("fire_export_onnx_test_{}.onnx", std::process::id()));
    export_onnx_file(&prog, &path, DEFAULT_ONNX_OPSET).expect("write onnx file");
    let disk_bytes = fs::read(&path).expect("read onnx file");
    assert_eq!(disk_bytes, bytes);
    let _ = fs::remove_file(&path);
}

#[test]
fn export_covers_sdpa_cross_entropy_and_reduce_var() {
    let mut gb = GraphBuilder::new();
    let q = gb.input(Shape::new(&[1, 2, 4, 8]), DType::F32);
    let k = gb.input(Shape::new(&[1, 2, 4, 8]), DType::F32);
    let v = gb.input(Shape::new(&[1, 2, 4, 8]), DType::F32);
    let targets = gb.input(Shape::new(&[8]), DType::I32);

    let attn = gb.sdpa(q, k, v, false, false).expect("sdpa");
    let flat = gb.reshape(attn, vec![8, 8]).expect("flat");
    let var = gb.reduce(ReduceOp::Var, flat, vec![1], false).expect("var");
    let ce = gb.cross_entropy(flat, targets).expect("ce");
    let graph = gb.finish_multi(vec![var, ce]).expect("finish multi");

    let specs = vec![
        TensorSpec {
            name: "q".into(),
            shape: vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Static(8),
            ],
            dtype: DType::F32,
        },
        TensorSpec {
            name: "k".into(),
            shape: vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Static(8),
            ],
            dtype: DType::F32,
        },
        TensorSpec {
            name: "v".into(),
            shape: vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Static(8),
            ],
            dtype: DType::F32,
        },
        TensorSpec {
            name: "targets".into(),
            shape: vec![SymDim::Static(8)],
            dtype: DType::I32,
        },
    ];

    let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("export");
    let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("export onnx");
    let summary = inspect_onnx_bytes(&bytes).expect("inspect");
    assert_eq!(summary.input_names, vec!["q", "k", "v", "targets"]);
    assert_eq!(summary.output_names, vec!["output_0", "output_1"]);
    assert!(summary
        .op_types
        .contains(&"SoftmaxCrossEntropyLoss".to_string()));
    assert!(summary.op_types.contains(&"Softmax".to_string()));
    assert!(summary.op_types.contains(&"ReduceMean".to_string()));
}

#[test]
fn export_covers_rmsnorm_embedding_reshape_transpose_reduce_and_fused_chain() {
    let mut gb = GraphBuilder::new();
    let idx = gb.input(Shape::new(&[2, 3]), DType::I32);
    let emb_w = gb.input(Shape::new(&[16, 4]), DType::F32);
    let rms_w = gb.input(Shape::new(&[4]), DType::F32);

    let emb = gb.embedding(emb_w, idx).expect("emb"); // [2, 3, 4]
    let rms = gb.rms_norm(emb, rms_w, 1e-6).expect("rms");
    let t = gb.transpose(rms, 1, 2).expect("transpose"); // [2, 4, 3]
    let r = gb.reshape(t, vec![-1, 12]).expect("reshape"); // [2, 12]
    let s1 = gb.unary(UnaryOp::Silu, r);
    let s2 = gb.unary(UnaryOp::Tanh, s1); // fuses with Silu under optimize_graph
    let red = gb
        .reduce(ReduceOp::Mean, s2, vec![1], false)
        .expect("reduce");
    let graph = gb.finish(red).expect("finish");
    let (opt_graph, _) = optimize_graph(graph);

    let params = vec![
        (
            "emb.weight".to_string(),
            Tensor::ones(&[16, 4], DType::F32, Device::Cpu).expect("emb_w"),
        ),
        (
            "rms.weight".to_string(),
            Tensor::ones(&[4], DType::F32, Device::Cpu).expect("rms_w"),
        ),
    ];
    let user_specs = vec![TensorSpec {
        name: "token_ids".to_string(),
        shape: vec![SymDim::Symbolic("B".to_string()), SymDim::Static(3)],
        dtype: DType::I32,
    }];

    let prog = export_program(opt_graph, params, user_specs, Vec::new()).expect("export");
    let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("export onnx");
    let summary = inspect_onnx_bytes(&bytes).expect("inspect onnx");

    assert_eq!(summary.ir_version, 9);
    assert_eq!(summary.opset_version, 18);
    assert_eq!(summary.num_initializers, 2);
    assert!(summary.op_types.contains(&"Gather".to_string()));
    assert!(summary
        .op_types
        .contains(&"SimplifiedLayerNormalization".to_string()));
    assert!(summary.op_types.contains(&"Transpose".to_string()));
    assert!(summary.op_types.contains(&"Reshape".to_string()));
    assert!(summary.op_types.contains(&"Sigmoid".to_string()));
    assert!(summary.op_types.contains(&"Mul".to_string()));
    assert!(summary.op_types.contains(&"Tanh".to_string()));
    assert!(summary.op_types.contains(&"ReduceMean".to_string()));
}

#[test]
fn dtype_to_onnx_mapping_matches_standard_table() {
    assert_eq!(dtype_to_onnx_elem_type(DType::F32), 1);
    assert_eq!(dtype_to_onnx_elem_type(DType::U8), 2);
    assert_eq!(dtype_to_onnx_elem_type(DType::I8), 3);
    assert_eq!(dtype_to_onnx_elem_type(DType::U16), 4);
    assert_eq!(dtype_to_onnx_elem_type(DType::I16), 5);
    assert_eq!(dtype_to_onnx_elem_type(DType::I32), 6);
    assert_eq!(dtype_to_onnx_elem_type(DType::I64), 7);
    assert_eq!(dtype_to_onnx_elem_type(DType::Bool), 9);
    assert_eq!(dtype_to_onnx_elem_type(DType::F16), 10);
    assert_eq!(dtype_to_onnx_elem_type(DType::F64), 11);
    assert_eq!(dtype_to_onnx_elem_type(DType::U32), 12);
    assert_eq!(dtype_to_onnx_elem_type(DType::U64), 13);
    assert_eq!(dtype_to_onnx_elem_type(DType::Complex64), 14);
    assert_eq!(dtype_to_onnx_elem_type(DType::Complex128), 15);
    assert_eq!(dtype_to_onnx_elem_type(DType::BF16), 16);
    assert_eq!(dtype_to_onnx_elem_type(DType::F8E4M3Fn), 17);
    assert_eq!(dtype_to_onnx_elem_type(DType::F8E5M2), 19);
}

#[test]
fn inspect_rejects_corrupt_or_empty_onnx_bytes() {
    assert!(inspect_onnx_bytes(&[]).is_err());
    assert!(inspect_onnx_bytes(&[0x08, 0x09]).is_err()); // missing graph
    assert!(inspect_onnx_bytes(&[0xFF, 0xFF, 0xFF]).is_err()); // truncated varint
}

#[derive(Debug)]
struct ParsedNode {
    op_type: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    int_attrs: Vec<(String, i64)>,
    string_attrs: Vec<(String, String)>,
    tensor_attr_dims: Option<(Vec<i64>, i32, Vec<u8>)>,
}

fn parse_onnx_nodes(bytes: &[u8]) -> Vec<ParsedNode> {
    let mut out = Vec::new();
    let mut mr = ProtoReader::new(bytes);
    while let Some((mf, mv)) = mr.next_field().expect("model field") {
        if mf == 7 {
            let mut gr = mv.as_submessage().expect("graph");
            while let Some((gf, gv)) = gr.next_field().expect("graph field") {
                if gf == 1 {
                    let mut nr = gv.as_submessage().expect("node");
                    let mut op_type = String::new();
                    let mut inputs = Vec::new();
                    let mut outputs = Vec::new();
                    let mut int_attrs = Vec::new();
                    let mut string_attrs = Vec::new();
                    let mut tensor_attr_dims = None;
                    while let Some((nf, nv)) = nr.next_field().expect("node field") {
                        match nf {
                            1 => inputs.push(nv.as_str().expect("in").to_string()),
                            2 => outputs.push(nv.as_str().expect("out").to_string()),
                            4 => op_type = nv.as_str().expect("op").to_string(),
                            5 => {
                                let mut ar = nv.as_submessage().expect("attr");
                                let mut aname = String::new();
                                let mut aval_i: Option<i64> = None;
                                let mut aval_s: Option<String> = None;
                                let mut atensor: Option<(Vec<i64>, i32, Vec<u8>)> = None;
                                while let Some((af, av)) = ar.next_field().expect("attr field") {
                                    match af {
                                        1 => aname = av.as_str().expect("aname").to_string(),
                                        3 => aval_i = Some(av.as_i64().expect("ai")),
                                        4 => aval_s = Some(av.as_str().expect("as").to_string()),
                                        5 => {
                                            let mut tr = av.as_submessage().expect("tensor");
                                            let mut dims = Vec::new();
                                            let mut dt = 0i32;
                                            let mut raw = Vec::new();
                                            while let Some((tf, tv)) = tr.next_field().expect("tf")
                                            {
                                                match tf {
                                                    1 => match tv {
                                                        ProtoField::LengthDelimited(_) => {
                                                            dims =
                                                                tv.as_packed_i64().expect("dims");
                                                        }
                                                        ProtoField::Varint(_) => {
                                                            dims.push(tv.as_i64().expect("dim"));
                                                        }
                                                        _ => {}
                                                    },
                                                    2 => dt = tv.as_i32().expect("dt"),
                                                    9 => raw = tv.as_bytes().expect("raw").to_vec(),
                                                    _ => {}
                                                }
                                            }
                                            atensor = Some((dims, dt, raw));
                                        }
                                        _ => {}
                                    }
                                }
                                if let Some(v) = aval_i {
                                    int_attrs.push((aname.clone(), v));
                                }
                                if let Some(s) = aval_s {
                                    string_attrs.push((aname, s));
                                }
                                if let Some(t) = atensor {
                                    tensor_attr_dims = Some(t);
                                }
                            }
                            _ => {}
                        }
                    }
                    out.push(ParsedNode {
                        op_type,
                        inputs,
                        outputs,
                        int_attrs,
                        string_attrs,
                        tensor_attr_dims,
                    });
                }
            }
        }
    }
    out
}

#[test]
fn export_kl_div_batchmean_uses_dynamic_shape_gather_cast_div() {
    let mut gb = GraphBuilder::new();
    let inp = gb.input(Shape::new(&[4, 8]), DType::F32);
    let tgt = gb.input(Shape::new(&[4, 8]), DType::F32);
    let loss = gb.kl_div_loss(inp, tgt, true, false).expect("kl");
    let graph = gb.finish(loss).expect("finish");

    let specs = vec![
        TensorSpec {
            name: "log_probs".into(),
            shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(8)],
            dtype: DType::F32,
        },
        TensorSpec {
            name: "targets".into(),
            shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(8)],
            dtype: DType::F32,
        },
    ];
    let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("export");
    let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
    let summary = inspect_onnx_bytes(&bytes).expect("inspect");

    assert!(summary.op_types.contains(&"Shape".to_string()));
    assert!(summary.op_types.contains(&"Gather".to_string()));
    assert!(summary.op_types.contains(&"Cast".to_string()));
    assert!(summary.op_types.contains(&"ReduceSum".to_string()));
    assert!(summary.op_types.contains(&"Div".to_string()));

    let nodes = parse_onnx_nodes(&bytes);
    let gather = nodes
        .iter()
        .find(|n| n.op_type == "Gather")
        .expect("Gather node");
    assert!(gather.int_attrs.contains(&("axis".to_string(), 0)));
    // Gather index must be a 0-D scalar I64 constant with value 0 so Gather returns a scalar.
    let idx_const = nodes
        .iter()
        .find(|n| n.op_type == "Constant" && n.outputs.first() == gather.inputs.get(1))
        .expect("scalar index Constant");
    let (dims, dt, raw) = idx_const.tensor_attr_dims.as_ref().expect("tensor attr");
    assert!(
        dims.is_empty(),
        "Gather index must be 0-D scalar, got {dims:?}"
    );
    assert_eq!(*dt, dtype_to_onnx_elem_type(DType::I64));
    assert_eq!(raw.as_slice(), &0i64.to_le_bytes());

    let cast = nodes
        .iter()
        .find(|n| n.op_type == "Cast")
        .expect("Cast node");
    assert!(cast.int_attrs.contains(&(
        "to".to_string(),
        i64::from(dtype_to_onnx_elem_type(DType::F32))
    )));
}

#[test]
fn export_group_norm_opset18_uses_num_groups_scale_bias_and_channel_affine() {
    // 4D input [2, 6, 4, 4] with num_groups=2 (num_groups != C) and affine weight/bias [6]
    let mut gb = GraphBuilder::new();
    let x = gb.input(Shape::new(&[2, 6, 4, 4]), DType::F32);
    let w = gb.input(Shape::new(&[6]), DType::F32);
    let b = gb.input(Shape::new(&[6]), DType::F32);
    let gn = gb.group_norm(x, Some(w), Some(b), 2, 1e-5).expect("gn");
    let graph = gb.finish(gn).expect("finish");

    let params = vec![
        (
            "gn.weight".into(),
            Tensor::ones(&[6], DType::F32, Device::Cpu).expect("w"),
        ),
        (
            "gn.bias".into(),
            Tensor::zeros(&[6], DType::F32, Device::Cpu).expect("b"),
        ),
    ];
    let specs = vec![TensorSpec {
        name: "x".into(),
        shape: vec![
            SymDim::Symbolic("N".into()),
            SymDim::Static(6),
            SymDim::Static(4),
            SymDim::Static(4),
        ],
        dtype: DType::F32,
    }];
    let prog = export_program(graph, params, specs, Vec::new()).expect("export");
    let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
    let summary = inspect_onnx_bytes(&bytes).expect("inspect");

    assert!(summary.op_types.contains(&"GroupNormalization".to_string()));
    assert!(summary.op_types.contains(&"Reshape".to_string()));
    assert!(summary.op_types.contains(&"Mul".to_string()));
    assert!(summary.op_types.contains(&"Add".to_string()));

    let nodes = parse_onnx_nodes(&bytes);
    let gn_node = nodes
        .iter()
        .find(|n| n.op_type == "GroupNormalization")
        .expect("GroupNormalization");
    assert!(gn_node.int_attrs.contains(&("num_groups".to_string(), 2)));

    // Both scale and bias fed into GroupNormalization must have shape [num_groups] = [2].
    for input_idx in [1usize, 2] {
        let c_node = nodes
            .iter()
            .find(|n| n.op_type == "Constant" && n.outputs.first() == gn_node.inputs.get(input_idx))
            .expect("gn scale/bias constant");
        let (dims, _, _) = c_node.tensor_attr_dims.as_ref().expect("tensor attr");
        assert_eq!(
            dims,
            &vec![2i64],
            "GroupNormalization input {input_idx} must have shape [num_groups]"
        );
    }

    // Affine reshape target for rank-4 input must be [1, -1, 1, 1].
    let reshape_node = nodes
        .iter()
        .find(|n| n.op_type == "Reshape")
        .expect("Reshape");
    let shape_c = nodes
        .iter()
        .find(|n| n.op_type == "Constant" && n.outputs.first() == reshape_node.inputs.get(1))
        .expect("affine shape constant");
    let (sdims, _, sraw) = shape_c.tensor_attr_dims.as_ref().expect("shape tensor");
    assert_eq!(sdims, &vec![4i64]);
    let shape_vals: Vec<i64> = sraw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| i64::from_le_bytes(c))
        .collect();
    assert_eq!(shape_vals, vec![1, -1, 1, 1]);

    // Also test rank-2 input [2, 6] with num_groups=3 -> affine reshape target [1, -1].
    let mut gb2 = GraphBuilder::new();
    let x2 = gb2.input(Shape::new(&[2, 6]), DType::F32);
    let w2 = gb2.input(Shape::new(&[6]), DType::F32);
    let gn2 = gb2.group_norm(x2, Some(w2), None, 3, 1e-5).expect("gn2");
    let g2 = gb2.finish(gn2).expect("finish2");
    let prog2 = export_program(
        g2,
        vec![(
            "w".into(),
            Tensor::ones(&[6], DType::F32, Device::Cpu).expect("w2"),
        )],
        vec![TensorSpec {
            name: "x2".into(),
            shape: vec![SymDim::Static(2), SymDim::Static(6)],
            dtype: DType::F32,
        }],
        Vec::new(),
    )
    .expect("export2");
    let bytes2 = export_onnx_bytes(&prog2, DEFAULT_ONNX_OPSET).expect("onnx2");
    let nodes2 = parse_onnx_nodes(&bytes2);
    let r2 = nodes2
        .iter()
        .find(|n| n.op_type == "Reshape")
        .expect("Reshape 2D");
    let sc2 = nodes2
        .iter()
        .find(|n| n.op_type == "Constant" && n.outputs.first() == r2.inputs.get(1))
        .expect("shape const 2D");
    let (_, _, sraw2) = sc2.tensor_attr_dims.as_ref().expect("shape tensor 2D");
    let vals2: Vec<i64> = sraw2
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| i64::from_le_bytes(c))
        .collect();
    assert_eq!(vals2, vec![1, -1]);
}

#[test]
fn export_gelu_lowers_to_opset18_erf_decomposition() {
    let mut gb = GraphBuilder::new();
    let x = gb.input(Shape::new(&[2, 4]), DType::F32);
    let y = gb.unary(UnaryOp::Gelu, x);
    let graph = gb.finish(y).expect("finish");

    let specs = vec![TensorSpec {
        name: "x".into(),
        shape: vec![SymDim::Static(2), SymDim::Static(4)],
        dtype: DType::F32,
    }];
    let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("export");
    let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
    let summary = inspect_onnx_bytes(&bytes).expect("inspect");

    assert!(
        !summary.op_types.contains(&"Gelu".to_string()),
        "Opset 18 must NOT emit Opset-20 Gelu op: {:?}",
        summary.op_types
    );
    assert!(summary.op_types.contains(&"Erf".to_string()));
    assert!(summary.op_types.contains(&"Add".to_string()));
    assert_eq!(summary.op_types.iter().filter(|op| *op == "Mul").count(), 3);
}

#[test]
fn export_circular_pad_lowers_to_opset18_slice_and_concat() {
    // Positive multi-axis circular pad (W: left=1, right=2; H: left=0, right=1)
    let mut gb = GraphBuilder::new();
    let x = gb.input(Shape::new(&[1, 2, 4, 5]), DType::F32);
    let p = gb
        .pad(x, vec![1, 2, 0, 1], IrPadMode::Circular, 0.0)
        .expect("pad");
    let graph = gb.finish(p).expect("finish");

    let specs = vec![TensorSpec {
        name: "x".into(),
        shape: vec![
            SymDim::Symbolic("N".into()),
            SymDim::Static(2),
            SymDim::Static(4),
            SymDim::Static(5),
        ],
        dtype: DType::F32,
    }];
    let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("export");
    let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
    let summary = inspect_onnx_bytes(&bytes).expect("inspect");

    assert!(
        !summary.op_types.contains(&"Pad".to_string()),
        "Circular pad must NOT emit Pad(mode='wrap') in Opset 18: {:?}",
        summary.op_types
    );
    assert!(
        !bytes.windows(4).any(|w| w == b"wrap"),
        "Opset-19 'wrap' attribute string must not appear in Opset-18 bytes"
    );
    assert!(summary.op_types.contains(&"Slice".to_string()));
    assert!(summary.op_types.contains(&"Concat".to_string()));

    // Negative crop circular pad emits pure Slice (no Concat, no Pad).
    let mut gb_crop = GraphBuilder::new();
    let xc = gb_crop.input(Shape::new(&[1, 2, 4, 5]), DType::F32);
    let pc = gb_crop
        .pad(xc, vec![-1, -1], IrPadMode::Circular, 0.0)
        .expect("crop");
    let gc = gb_crop.finish(pc).expect("finish crop");
    let prog_c = export_program(
        gc,
        Vec::new(),
        vec![TensorSpec {
            name: "x".into(),
            shape: vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Static(5),
            ],
            dtype: DType::F32,
        }],
        Vec::new(),
    )
    .expect("export crop");
    let bytes_c = export_onnx_bytes(&prog_c, DEFAULT_ONNX_OPSET).expect("onnx crop");
    let sum_c = inspect_onnx_bytes(&bytes_c).expect("inspect crop");
    assert!(!sum_c.op_types.contains(&"Pad".to_string()));
    assert!(sum_c.op_types.contains(&"Slice".to_string()));
    assert!(!sum_c.op_types.contains(&"Concat".to_string()));
}

#[test]
fn export_adaptive_avg_pool2d_rejects_non_divisible_and_allows_divisible() {
    // Non-divisible 5x5 -> 2x2 must return Err(FireError::UnknownOp(_))
    let mut gb_bad = GraphBuilder::new();
    let x_bad = gb_bad.input(Shape::new(&[1, 2, 5, 5]), DType::F32);
    let p_bad = gb_bad.adaptive_avg_pool2d(x_bad, [2, 2]).expect("ir pool");
    let g_bad = gb_bad.finish(p_bad).expect("finish bad");
    let prog_bad = export_program(
        g_bad,
        Vec::new(),
        vec![TensorSpec {
            name: "x".into(),
            shape: vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Static(5),
                SymDim::Static(5),
            ],
            dtype: DType::F32,
        }],
        Vec::new(),
    )
    .expect("export bad");
    let err = export_onnx_bytes(&prog_bad, DEFAULT_ONNX_OPSET)
        .expect_err("non-divisible AdaptiveAvgPool2d must fail ONNX opset 18 export");
    assert!(
        matches!(err, FireError::UnknownOp(_)),
        "expected FireError::UnknownOp, got {err:?}"
    );

    // Divisible 4x6 -> 2x3 emits AveragePool; [1, 1] emits GlobalAveragePool.
    let mut gb_ok = GraphBuilder::new();
    let x_ok = gb_ok.input(Shape::new(&[1, 2, 4, 6]), DType::F32);
    let p_div = gb_ok.adaptive_avg_pool2d(x_ok, [2, 3]).expect("div");
    let p_gap = gb_ok.adaptive_avg_pool2d(p_div, [1, 1]).expect("gap");
    let g_ok = gb_ok.finish(p_gap).expect("finish ok");
    let prog_ok = export_program(
        g_ok,
        Vec::new(),
        vec![TensorSpec {
            name: "x".into(),
            shape: vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Static(6),
            ],
            dtype: DType::F32,
        }],
        Vec::new(),
    )
    .expect("export ok");
    let bytes_ok = export_onnx_bytes(&prog_ok, DEFAULT_ONNX_OPSET).expect("onnx ok");
    let sum_ok = inspect_onnx_bytes(&bytes_ok).expect("inspect ok");
    assert_eq!(sum_ok.op_types, vec!["AveragePool", "GlobalAveragePool"]);
}

#[test]
fn export_addcmul_mixed_dtype_emits_cast() {
    let mut gb = GraphBuilder::new();
    let inp = gb.input(Shape::new(&[2, 3]), DType::F16);
    let t1 = gb.input(Shape::new(&[2, 1]), DType::F32);
    let t2 = gb.input(Shape::new(&[1, 3]), DType::F32);
    let out = gb.addcmul(inp, t1, t2, 0.75).expect("addcmul");
    let graph = gb.finish(out).expect("finish");

    let specs = vec![
        TensorSpec {
            name: "inp".into(),
            shape: vec![SymDim::Static(2), SymDim::Static(3)],
            dtype: DType::F16,
        },
        TensorSpec {
            name: "t1".into(),
            shape: vec![SymDim::Static(2), SymDim::Static(1)],
            dtype: DType::F32,
        },
        TensorSpec {
            name: "t2".into(),
            shape: vec![SymDim::Static(1), SymDim::Static(3)],
            dtype: DType::F32,
        },
    ];
    let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("export");
    let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
    let nodes = parse_onnx_nodes(&bytes);

    let casts: Vec<&ParsedNode> = nodes.iter().filter(|n| n.op_type == "Cast").collect();
    assert_eq!(
        casts.len(),
        1,
        "expected exactly 1 Cast node for F16 operand, got {casts:?}"
    );
    assert_eq!(casts[0].inputs, vec!["inp".to_string()]);
    assert!(casts[0].int_attrs.contains(&(
        "to".to_string(),
        i64::from(dtype_to_onnx_elem_type(DType::F32))
    )));

    let add = nodes.iter().find(|n| n.op_type == "Add").expect("Add node");
    assert_eq!(
        add.inputs.first(),
        casts[0].outputs.first(),
        "Add must consume cast output instead of raw F16 input"
    );
}

#[test]
fn export_grid_sample_opset18_vs_opset20() {
    // 5D GridSample: fails at opset 18, succeeds with mode="linear" at opset 20.
    let mut gb5 = GraphBuilder::new();
    let x5 = gb5.input(Shape::new(&[1, 2, 3, 3, 3]), DType::F32);
    let g5 = gb5.input(Shape::new(&[1, 2, 2, 2, 3]), DType::F32);
    let gs5 = gb5.grid_sample(x5, g5, 0, 0, false).expect("gs5");
    let graph5 = gb5.finish(gs5).expect("finish5");
    let prog5 = export_program(
        graph5,
        Vec::new(),
        vec![
            TensorSpec {
                name: "x".into(),
                shape: vec![
                    SymDim::Static(1),
                    SymDim::Static(2),
                    SymDim::Static(3),
                    SymDim::Static(3),
                    SymDim::Static(3),
                ],
                dtype: DType::F32,
            },
            TensorSpec {
                name: "grid".into(),
                shape: vec![
                    SymDim::Static(1),
                    SymDim::Static(2),
                    SymDim::Static(2),
                    SymDim::Static(2),
                    SymDim::Static(3),
                ],
                dtype: DType::F32,
            },
        ],
        Vec::new(),
    )
    .expect("export5");

    let err18 = export_onnx_bytes(&prog5, 18).expect_err("5D GridSample must fail at opset 18");
    assert!(
        matches!(err18, FireError::UnknownOp(_)),
        "expected FireError::UnknownOp, got {err18:?}"
    );

    let bytes20 = export_onnx_bytes(&prog5, 20).expect("5D GridSample at opset 20");
    let sum20 = inspect_onnx_bytes(&bytes20).expect("inspect20");
    assert_eq!(sum20.opset_version, 20);
    let nodes20 = parse_onnx_nodes(&bytes20);
    let gs_node20 = nodes20
        .iter()
        .find(|n| n.op_type == "GridSample")
        .expect("GridSample node at opset 20");
    assert!(
        gs_node20
            .string_attrs
            .contains(&("mode".to_string(), "linear".to_string())),
        "opset 20 must emit mode='linear', got {:?}",
        gs_node20.string_attrs
    );

    // 4D GridSample: opset 18 emits "bilinear"/"bicubic", opset 20 emits "linear"/"cubic".
    let mut gb4 = GraphBuilder::new();
    let x4 = gb4.input(Shape::new(&[1, 2, 4, 4]), DType::F32);
    let g4 = gb4.input(Shape::new(&[1, 2, 2, 2]), DType::F32);
    let gs4 = gb4.grid_sample(x4, g4, 0, 1, true).expect("gs4");
    let graph4 = gb4.finish(gs4).expect("finish4");
    let prog4 = export_program(
        graph4,
        Vec::new(),
        vec![
            TensorSpec {
                name: "x".into(),
                shape: vec![
                    SymDim::Static(1),
                    SymDim::Static(2),
                    SymDim::Static(4),
                    SymDim::Static(4),
                ],
                dtype: DType::F32,
            },
            TensorSpec {
                name: "grid".into(),
                shape: vec![
                    SymDim::Static(1),
                    SymDim::Static(2),
                    SymDim::Static(2),
                    SymDim::Static(2),
                ],
                dtype: DType::F32,
            },
        ],
        Vec::new(),
    )
    .expect("export4");

    let b4_18 = export_onnx_bytes(&prog4, 18).expect("4D opset 18");
    let n4_18 = parse_onnx_nodes(&b4_18);
    let gs4_18 = n4_18
        .iter()
        .find(|n| n.op_type == "GridSample")
        .expect("gs4_18");
    assert!(gs4_18
        .string_attrs
        .contains(&("mode".to_string(), "bilinear".to_string())));

    let b4_20 = export_onnx_bytes(&prog4, 20).expect("4D opset 20");
    let n4_20 = parse_onnx_nodes(&b4_20);
    let gs4_20 = n4_20
        .iter()
        .find(|n| n.op_type == "GridSample")
        .expect("gs4_20");
    assert!(gs4_20
        .string_attrs
        .contains(&("mode".to_string(), "linear".to_string())));
}

#[test]
fn export_slice_clamps_usize_max_and_rejects_zero_step() {
    let mut gb = GraphBuilder::new();
    let x = gb.input(Shape::new(&[2, 6]), DType::F32);
    let sl = gb.slice(x, 1, 1, usize::MAX, 2).expect("slice");
    let graph = gb.finish(sl).expect("finish");
    let prog = export_program(
        graph,
        Vec::new(),
        vec![TensorSpec {
            name: "x".into(),
            shape: vec![SymDim::Static(2), SymDim::Static(6)],
            dtype: DType::F32,
        }],
        Vec::new(),
    )
    .expect("export");
    let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
    let nodes = parse_onnx_nodes(&bytes);
    let slice_node = nodes
        .iter()
        .find(|n| n.op_type == "Slice")
        .expect("Slice node");
    let ends_c = nodes
        .iter()
        .find(|n| n.op_type == "Constant" && n.outputs.first() == slice_node.inputs.get(2))
        .expect("slice ends constant");
    let (_, _, raw) = ends_c.tensor_attr_dims.as_ref().expect("ends tensor");
    assert_eq!(raw.as_slice(), &i64::MAX.to_le_bytes());

    // Mutating step to 0 must be rejected cleanly with InvalidArgument.
    let mut prog_bad = prog.clone();
    prog_bad.graph.nodes[sl].op = IrOp::Slice {
        input: x,
        dim: 1,
        start: 0,
        end: 2,
        step: 0,
    };
    assert!(matches!(
        export_onnx_bytes(&prog_bad, DEFAULT_ONNX_OPSET),
        Err(FireError::InvalidArgument(_))
    ));
}

#[test]
fn export_squeeze_rejects_symbolic_dim_with_example_size_one() {
    let mut gb = GraphBuilder::new();
    let x = gb.input(Shape::new(&[1, 4]), DType::F32);
    let sq = gb.squeeze(x, Some(0)).expect("squeeze");
    let graph = gb.finish(sq).expect("finish");
    let prog = export_program(
        graph,
        Vec::new(),
        vec![TensorSpec {
            name: "x".into(),
            shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(4)],
            dtype: DType::F32,
        }],
        Vec::new(),
    )
    .expect("export");
    assert!(matches!(
        export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET),
        Err(FireError::InvalidArgument(_))
    ));
}
