use std::fs;

use fire_compile::ir_wave14::{FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_SOFTCAP_CAUSAL};
use fire_compile::{IrGraph, IrNode, IrOp, SymDim};
use fire_types::{DType, Shape};

use crate::export_prog::{export_program, ExportedProgram, TensorSpec};
use crate::onnx::{
    dtype_to_onnx_elem_type, export_onnx_bytes, inspect_onnx_bytes, DEFAULT_ONNX_OPSET,
    ONNX_IR_VERSION,
};
use crate::proto_wire::{ProtoField, ProtoReader};

#[derive(Debug, Default)]
struct InspectedTensor {
    dims: Vec<i64>,
    data_type: i32,
    raw_data: Vec<u8>,
}

#[derive(Debug, Default)]
struct InspectedNode {
    domain: String,
    op_type: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    int_attrs: Vec<(String, i64)>,
    float_attrs: Vec<(String, f32)>,
    str_attrs: Vec<(String, String)>,
    ints_attrs: Vec<(String, Vec<i64>)>,
    tensor_attrs: Vec<(String, InspectedTensor)>,
}

fn parse_nodes_and_domains(onnx_bytes: &[u8]) -> (Vec<(String, i64)>, Vec<InspectedNode>) {
    let mut opsets = Vec::new();
    let mut nodes = Vec::new();
    let mut mr = ProtoReader::new(onnx_bytes);
    while let Some((f, fld)) = mr.next_field().expect("model field") {
        if f == 8 {
            let mut or = fld.as_submessage().expect("opset");
            let (mut dom, mut ver) = (String::new(), 0i64);
            while let Some((of, ofld)) = or.next_field().expect("opset fld") {
                match of {
                    1 => dom = ofld.as_str().expect("dom").to_string(),
                    2 => ver = ofld.as_i64().expect("ver"),
                    _ => {}
                }
            }
            opsets.push((dom, ver));
        } else if f == 7 {
            let mut gr = fld.as_submessage().expect("graph");
            while let Some((gf, gfld)) = gr.next_field().expect("graph fld") {
                if gf == 1 {
                    let mut nr = gfld.as_submessage().expect("node");
                    let mut n = InspectedNode::default();
                    while let Some((nf, nfld)) = nr.next_field().expect("node fld") {
                        match nf {
                            1 => n.inputs.push(nfld.as_str().expect("in").to_string()),
                            2 => n.outputs.push(nfld.as_str().expect("out").to_string()),
                            4 => n.op_type = nfld.as_str().expect("op").to_string(),
                            7 => n.domain = nfld.as_str().expect("dom").to_string(),
                            5 => {
                                let mut ar = nfld.as_submessage().expect("attr");
                                let mut aname = String::new();
                                let mut a_i: Option<i64> = None;
                                let mut a_f: Option<f32> = None;
                                let mut a_s: Option<String> = None;
                                let mut a_ints: Option<Vec<i64>> = None;
                                let mut a_tensor: Option<InspectedTensor> = None;
                                while let Some((af, afld)) = ar.next_field().expect("af") {
                                    match af {
                                        1 => aname = afld.as_str().expect("an").to_string(),
                                        2 => a_f = Some(afld.as_f32().expect("af32")),
                                        3 => a_i = Some(afld.as_i64().expect("ai64")),
                                        4 => {
                                            a_s = Some(
                                                String::from_utf8_lossy(
                                                    afld.as_bytes().expect("as"),
                                                )
                                                .into_owned(),
                                            );
                                        }
                                        5 => {
                                            let mut tr = afld.as_submessage().expect("tensor attr");
                                            let mut t = InspectedTensor::default();
                                            while let Some((tf, tfld)) =
                                                tr.next_field().expect("tf")
                                            {
                                                match tf {
                                                    1 => match tfld {
                                                        ProtoField::LengthDelimited(_) => {
                                                            t.dims = tfld
                                                                .as_packed_i64()
                                                                .expect("tdims");
                                                        }
                                                        ProtoField::Varint(_) => {
                                                            t.dims.push(tfld.as_i64().expect("td"));
                                                        }
                                                        _ => {}
                                                    },
                                                    2 => {
                                                        t.data_type =
                                                            tfld.as_i64().expect("tdt") as i32;
                                                    }
                                                    9 => {
                                                        t.raw_data =
                                                            tfld.as_bytes().expect("traw").to_vec();
                                                    }
                                                    _ => {}
                                                }
                                            }
                                            a_tensor = Some(t);
                                        }
                                        8 => match afld {
                                            ProtoField::LengthDelimited(_) => {
                                                a_ints = Some(afld.as_packed_i64().expect("aints"));
                                            }
                                            ProtoField::Varint(_) => {
                                                a_ints
                                                    .get_or_insert_with(Vec::new)
                                                    .push(afld.as_i64().expect("aint"));
                                            }
                                            _ => {}
                                        },
                                        _ => {}
                                    }
                                }
                                if let Some(v) = a_i {
                                    n.int_attrs.push((aname.clone(), v));
                                }
                                if let Some(v) = a_f {
                                    n.float_attrs.push((aname.clone(), v));
                                }
                                if let Some(v) = a_s {
                                    n.str_attrs.push((aname.clone(), v));
                                }
                                if let Some(v) = a_ints {
                                    n.ints_attrs.push((aname.clone(), v));
                                }
                                if let Some(v) = a_tensor {
                                    n.tensor_attrs.push((aname, v));
                                }
                            }
                            _ => {}
                        }
                    }
                    nodes.push(n);
                }
            }
        }
    }
    (opsets, nodes)
}

fn make_single_op_program(
    inputs: &[(&str, Vec<usize>, DType)],
    op: IrOp,
    out_shape: Vec<usize>,
    out_dtype: DType,
) -> ExportedProgram {
    let mut nodes = Vec::new();
    let mut input_ids = Vec::new();
    let mut specs = Vec::new();
    for (slot, (name, dims, dt)) in inputs.iter().enumerate() {
        nodes.push(IrNode {
            id: slot,
            op: IrOp::Input(slot),
            shape: Shape::new(dims),
            dtype: *dt,
        });
        input_ids.push(slot);
        specs.push(TensorSpec {
            name: (*name).to_string(),
            shape: dims.iter().map(|&d| SymDim::Static(d)).collect(),
            dtype: *dt,
        });
    }
    let out_id = nodes.len();
    nodes.push(IrNode {
        id: out_id,
        op,
        shape: Shape::new(&out_shape),
        dtype: out_dtype,
    });
    let graph = IrGraph {
        nodes,
        input_sym_shapes: vec![None; input_ids.len()],
        input_devices: vec![None; input_ids.len()],
        input_ids,
        output: out_id,
        outputs: vec![out_id],
    };
    export_program(graph, Vec::new(), specs, Vec::new()).expect("export_program")
}

fn assert_json_roundtrip(prog: &ExportedProgram, tag: &str) {
    let dir = std::env::temp_dir().join(format!("fire_wave14_json_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    prog.save_bundle(&dir).expect("save_bundle");
    let loaded = ExportedProgram::load_bundle(&dir).expect("load_bundle");
    assert_eq!(loaded.graph.nodes.len(), prog.graph.nodes.len(), "{tag}");
    assert_eq!(loaded.output_specs, prog.output_specs, "{tag}");
    // Re-export ONNX from reloaded program to ensure full structural fidelity.
    let orig_onnx = export_onnx_bytes(prog, DEFAULT_ONNX_OPSET).expect("orig onnx");
    let load_onnx = export_onnx_bytes(&loaded, DEFAULT_ONNX_OPSET).expect("load onnx");
    assert_eq!(
        orig_onnx, load_onnx,
        "{tag}: ONNX bytes differ after JSON roundtrip"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave14_all_24_ops_json_roundtrip_and_onnx_export_inspect() {
    // 1. GroupedMm (with offs and bias)
    let p_gmm = make_single_op_program(
        &[
            ("a", vec![6, 4], DType::F32),
            ("b", vec![2, 4, 3], DType::F32),
            ("offs", vec![2], DType::I32),
            ("bias", vec![2, 3], DType::F32),
        ],
        IrOp::GroupedMm {
            a: 0,
            b: 1,
            offs: Some(2),
            bias: Some(3),
        },
        vec![6, 3],
        DType::F32,
    );
    assert_json_roundtrip(&p_gmm, "grouped_mm");
    let bytes = export_onnx_bytes(&p_gmm, DEFAULT_ONNX_OPSET).expect("gmm onnx");
    let sum = inspect_onnx_bytes(&bytes).expect("gmm inspect");
    assert_eq!(sum.ir_version, ONNX_IR_VERSION);
    assert_eq!(sum.opset_version, DEFAULT_ONNX_OPSET);
    let (opsets, nodes) = parse_nodes_and_domains(&bytes);
    assert!(opsets.contains(&("ai.fire".to_string(), 1)));
    assert_eq!(nodes[0].domain, "ai.fire");
    assert_eq!(nodes[0].op_type, "GroupedMm");

    // 2. ScaledGroupedMm
    let p_sgmm = make_single_op_program(
        &[
            ("a", vec![2, 3, 4], DType::F32),
            ("b", vec![2, 4, 5], DType::F32),
            ("sa", vec![2, 3, 1], DType::F32),
            ("sb", vec![2, 1, 5], DType::F32),
        ],
        IrOp::ScaledGroupedMm {
            a: 0,
            b: 1,
            scale_a: 2,
            scale_b: 3,
            offs: None,
            bias: None,
        },
        vec![2, 3, 5],
        DType::F32,
    );
    assert_json_roundtrip(&p_sgmm, "scaled_grouped_mm");
    let (_, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_sgmm, DEFAULT_ONNX_OPSET).expect("sgmm onnx"),
    );
    assert_eq!(nodes[0].domain, "ai.fire");
    assert_eq!(nodes[0].op_type, "ScaledGroupedMm");

    // 3. RoPE
    let p_rope = make_single_op_program(
        &[
            ("x", vec![1, 2, 4, 8], DType::F32),
            ("cos", vec![4, 4], DType::F32),
            ("sin", vec![4, 4], DType::F32),
        ],
        IrOp::RoPE {
            x: 0,
            cos: 1,
            sin: 2,
        },
        vec![1, 2, 4, 8],
        DType::F32,
    );
    assert_json_roundtrip(&p_rope, "rope");
    let (_, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_rope, DEFAULT_ONNX_OPSET).expect("rope onnx"),
    );
    assert_eq!(nodes[0].domain, "ai.fire");
    assert_eq!(nodes[0].op_type, "RoPE");

    // 4. LinearCrossEntropy
    let p_lce = make_single_op_program(
        &[
            ("hidden", vec![4, 8], DType::F32),
            ("weight", vec![16, 8], DType::F32),
            ("bias", vec![16], DType::F32),
            ("targets", vec![4], DType::I32),
        ],
        IrOp::LinearCrossEntropy {
            hidden: 0,
            weight: 1,
            bias: Some(2),
            targets: 3,
            ignore_index: Some(-100),
            label_smoothing: 0.1,
        },
        vec![],
        DType::F32,
    );
    assert_json_roundtrip(&p_lce, "linear_ce");
    let (_, nodes) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_lce, DEFAULT_ONNX_OPSET).expect("lce onnx"));
    assert_eq!(nodes[0].domain, "ai.fire");
    assert_eq!(nodes[0].op_type, "LinearCrossEntropy");
    assert!(nodes[0].int_attrs.contains(&("ignore_index".into(), -100)));

    // 5. FlexAttention
    let p_flex = make_single_op_program(
        &[
            ("q", vec![1, 4, 6, 8], DType::F32),
            ("k", vec![1, 2, 6, 8], DType::F32),
            ("v", vec![1, 2, 6, 8], DType::F32),
        ],
        IrOp::FlexAttention {
            q: 0,
            k: 1,
            v: 2,
            score_mod_code: FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
            param: 30.0,
            window: 0,
            enable_gqa: true,
        },
        vec![1, 4, 6, 8],
        DType::F32,
    );
    assert_json_roundtrip(&p_flex, "flex_attn");
    let (_, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_flex, DEFAULT_ONNX_OPSET).expect("flex onnx"),
    );
    assert_eq!(nodes[0].domain, "ai.fire");
    assert_eq!(nodes[0].op_type, "FlexAttention");
    assert!(nodes[0]
        .str_attrs
        .contains(&("score_mod".into(), "softcap_causal".into())));

    let p_flex_alibi = make_single_op_program(
        &[
            ("q", vec![1, 4, 6, 8], DType::F32),
            ("k", vec![1, 4, 6, 8], DType::F32),
            ("v", vec![1, 4, 6, 8], DType::F32),
        ],
        IrOp::FlexAttention {
            q: 0,
            k: 1,
            v: 2,
            score_mod_code: FLEX_SCORE_MOD_ALIBI,
            param: 0.0,
            window: 0,
            enable_gqa: false,
        },
        vec![1, 4, 6, 8],
        DType::F32,
    );
    assert_json_roundtrip(&p_flex_alibi, "flex_alibi");
    let (_, nodes_alibi) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_flex_alibi, DEFAULT_ONNX_OPSET).expect("flex alibi onnx"),
    );
    assert!(nodes_alibi[0]
        .str_attrs
        .contains(&("score_mod".into(), "alibi".into())));

    // 6. ConvTranspose1d
    let p_ct1 = make_single_op_program(
        &[
            ("x", vec![1, 2, 4], DType::F32),
            ("w", vec![2, 3, 3], DType::F32),
            ("b", vec![3], DType::F32),
        ],
        IrOp::ConvTranspose1d {
            input: 0,
            weight: 1,
            bias: Some(2),
            stride: 2,
            padding: 1,
            output_padding: 1,
            dilation: 1,
            groups: 1,
        },
        vec![1, 3, 8],
        DType::F32,
    );
    assert_json_roundtrip(&p_ct1, "conv_t1d");
    let (opsets, nodes) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_ct1, DEFAULT_ONNX_OPSET).expect("ct1 onnx"));
    assert_eq!(opsets.len(), 1);
    assert_eq!(nodes[0].op_type, "ConvTranspose");
    assert!(nodes[0]
        .ints_attrs
        .contains(&("output_padding".into(), vec![1])));

    // 7. ConvTranspose2d
    let p_ct2 = make_single_op_program(
        &[
            ("x", vec![1, 2, 4, 4], DType::F32),
            ("w", vec![2, 3, 3, 3], DType::F32),
        ],
        IrOp::ConvTranspose2d {
            input: 0,
            weight: 1,
            bias: None,
            stride: [2, 2],
            padding: [1, 1],
            output_padding: [1, 1],
            dilation: [1, 1],
            groups: 1,
        },
        vec![1, 3, 8, 8],
        DType::F32,
    );
    assert_json_roundtrip(&p_ct2, "conv_t2d");
    let (_, nodes) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_ct2, DEFAULT_ONNX_OPSET).expect("ct2 onnx"));
    assert_eq!(nodes[0].op_type, "ConvTranspose");

    // 8. ConvTranspose3d
    let p_ct3 = make_single_op_program(
        &[
            ("x", vec![1, 2, 3, 3, 3], DType::F32),
            ("w", vec![2, 3, 2, 2, 2], DType::F32),
        ],
        IrOp::ConvTranspose3d {
            input: 0,
            weight: 1,
            bias: None,
            stride: [1, 2, 2],
            padding: [0, 0, 0],
            output_padding: [0, 1, 0],
            dilation: [1, 1, 1],
            groups: 1,
        },
        vec![1, 3, 4, 7, 6],
        DType::F32,
    );
    assert_json_roundtrip(&p_ct3, "conv_t3d");
    let (_, nodes) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_ct3, DEFAULT_ONNX_OPSET).expect("ct3 onnx"));
    assert_eq!(nodes[0].op_type, "ConvTranspose");

    // 9. InstanceNorm
    let p_in = make_single_op_program(
        &[
            ("x", vec![2, 3, 4, 4], DType::F32),
            ("w", vec![3], DType::F32),
            ("b", vec![3], DType::F32),
        ],
        IrOp::InstanceNorm {
            input: 0,
            weight: Some(1),
            bias: Some(2),
            eps: 1e-5,
        },
        vec![2, 3, 4, 4],
        DType::F32,
    );
    assert_json_roundtrip(&p_in, "instance_norm");
    let (_, nodes) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_in, DEFAULT_ONNX_OPSET).expect("in onnx"));
    assert_eq!(nodes[0].op_type, "InstanceNormalization");

    // 10. AdaptiveMaxPool2d ([1,1] -> GlobalMaxPool, divisible -> MaxPool, non-divisible -> ai.fire)
    let p_amp1 = make_single_op_program(
        &[("x", vec![1, 2, 4, 4], DType::F32)],
        IrOp::AdaptiveMaxPool2d {
            input: 0,
            output_size: [1, 1],
        },
        vec![1, 2, 1, 1],
        DType::F32,
    );
    assert_json_roundtrip(&p_amp1, "amp_1x1");
    let sum =
        inspect_onnx_bytes(&export_onnx_bytes(&p_amp1, DEFAULT_ONNX_OPSET).expect("amp1 onnx"))
            .expect("inspect");
    assert_eq!(sum.op_types, vec!["GlobalMaxPool"]);

    let p_amp_nd = make_single_op_program(
        &[("x", vec![1, 2, 5, 5], DType::F32)],
        IrOp::AdaptiveMaxPool2d {
            input: 0,
            output_size: [2, 3],
        },
        vec![1, 2, 2, 3],
        DType::F32,
    );
    assert_json_roundtrip(&p_amp_nd, "amp_nd");
    let (_, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_amp_nd, DEFAULT_ONNX_OPSET).expect("amp_nd onnx"),
    );
    assert_eq!(nodes[0].domain, "ai.fire");
    assert_eq!(nodes[0].op_type, "AdaptiveMaxPool2d");

    // 11. AffineGrid (Opset-18 -> ai.fire, Opset-20 -> standard AffineGrid)
    let p_ag = make_single_op_program(
        &[("theta", vec![2, 2, 3], DType::F32)],
        IrOp::AffineGrid {
            theta: 0,
            size: vec![2, 3, 4, 5],
            align_corners: false,
        },
        vec![2, 4, 5, 2],
        DType::F32,
    );
    assert_json_roundtrip(&p_ag, "affine_grid");
    let (_, nodes18) = parse_nodes_and_domains(&export_onnx_bytes(&p_ag, 18).expect("ag 18"));
    assert_eq!(nodes18[0].domain, "ai.fire");
    assert_eq!(nodes18[0].op_type, "AffineGrid");
    let (opsets20, nodes20) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_ag, 20).expect("ag 20"));
    assert_eq!(opsets20, vec![("".to_string(), 20)]);
    assert!(nodes20
        .iter()
        .any(|n| n.domain.is_empty() && n.op_type == "AffineGrid"));

    // 12. Cdist (including p = +inf)
    let p_cd = make_single_op_program(
        &[
            ("x1", vec![2, 3, 4], DType::F32),
            ("x2", vec![2, 5, 4], DType::F32),
        ],
        IrOp::Cdist {
            x1: 0,
            x2: 1,
            p: f64::INFINITY,
        },
        vec![2, 3, 5],
        DType::F32,
    );
    assert_json_roundtrip(&p_cd, "cdist_inf");
    let (_, nodes) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_cd, DEFAULT_ONNX_OPSET).expect("cdist onnx"));
    assert_eq!(nodes[0].domain, "ai.fire");
    assert_eq!(nodes[0].op_type, "Cdist");

    // 13. Kron
    let p_kron = make_single_op_program(
        &[("a", vec![2, 3], DType::F32), ("b", vec![4, 5], DType::F32)],
        IrOp::Kron { a: 0, b: 1 },
        vec![8, 15],
        DType::F32,
    );
    assert_json_roundtrip(&p_kron, "kron");
    let (_, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_kron, DEFAULT_ONNX_OPSET).expect("kron onnx"),
    );
    assert_eq!(nodes[0].op_type, "Kron");

    // 14. Unfold
    let p_unf = make_single_op_program(
        &[("x", vec![2, 6], DType::F32)],
        IrOp::Unfold {
            input: 0,
            dim: 1,
            size: 3,
            step: 2,
        },
        vec![2, 2, 3],
        DType::F32,
    );
    assert_json_roundtrip(&p_unf, "unfold");
    let (_, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_unf, DEFAULT_ONNX_OPSET).expect("unfold onnx"),
    );
    assert_eq!(nodes[0].op_type, "Unfold");

    // 15. Cumsum
    let p_cs = make_single_op_program(
        &[("x", vec![2, 4], DType::F32)],
        IrOp::Cumsum { input: 0, dim: 1 },
        vec![2, 4],
        DType::F32,
    );
    assert_json_roundtrip(&p_cs, "cumsum");
    let sum =
        inspect_onnx_bytes(&export_onnx_bytes(&p_cs, DEFAULT_ONNX_OPSET).expect("cumsum onnx"))
            .expect("inspect");
    assert!(sum.op_types.contains(&"CumSum".to_string()));

    // 16. Topk
    let p_tk = make_single_op_program(
        &[("x", vec![2, 5], DType::F32)],
        IrOp::Topk {
            input: 0,
            k: 3,
            dim: 1,
            largest: false,
        },
        vec![2, 3],
        DType::F32,
    );
    assert_json_roundtrip(&p_tk, "topk");
    let (_, nodes) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_tk, DEFAULT_ONNX_OPSET).expect("topk onnx"));
    let tk = nodes.iter().find(|n| n.op_type == "TopK").expect("TopK");
    assert_eq!(tk.outputs.len(), 2);
    assert!(tk.int_attrs.contains(&("largest".into(), 0)));

    // 17. ScatterAdd
    let p_sa = make_single_op_program(
        &[
            ("x", vec![2, 4], DType::F32),
            ("idx", vec![2, 2], DType::I32),
            ("src", vec![2, 2], DType::F32),
        ],
        IrOp::ScatterAdd {
            input: 0,
            dim: 1,
            index: 1,
            src: 2,
        },
        vec![2, 4],
        DType::F32,
    );
    assert_json_roundtrip(&p_sa, "scatter_add");
    let (_, nodes) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_sa, DEFAULT_ONNX_OPSET).expect("sa onnx"));
    assert_eq!(nodes[0].op_type, "ScatterElements");
    assert!(nodes[0]
        .str_attrs
        .contains(&("reduction".into(), "add".into())));

    // 18 & 19. Triu & Tril
    let p_triu = make_single_op_program(
        &[("x", vec![3, 3], DType::F32)],
        IrOp::Triu {
            input: 0,
            diagonal: 1,
        },
        vec![3, 3],
        DType::F32,
    );
    assert_json_roundtrip(&p_triu, "triu");
    let (_, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_triu, DEFAULT_ONNX_OPSET).expect("triu onnx"),
    );
    let tr = nodes.iter().find(|n| n.op_type == "Trilu").expect("Trilu");
    assert!(tr.int_attrs.contains(&("upper".into(), 1)));

    let p_tril = make_single_op_program(
        &[("x", vec![3, 3], DType::F32)],
        IrOp::Tril {
            input: 0,
            diagonal: -1,
        },
        vec![3, 3],
        DType::F32,
    );
    assert_json_roundtrip(&p_tril, "tril");
    let (_, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_tril, DEFAULT_ONNX_OPSET).expect("tril onnx"),
    );
    let tr = nodes.iter().find(|n| n.op_type == "Trilu").expect("Trilu");
    assert!(tr.int_attrs.contains(&("upper".into(), 0)));

    // 20. MaskedFill (including -inf)
    let p_mf = make_single_op_program(
        &[
            ("x", vec![2, 4], DType::F32),
            ("mask", vec![1, 4], DType::Bool),
        ],
        IrOp::MaskedFill {
            input: 0,
            mask: 1,
            value: f64::NEG_INFINITY,
        },
        vec![2, 4],
        DType::F32,
    );
    assert_json_roundtrip(&p_mf, "masked_fill_neginf");
    let sum = inspect_onnx_bytes(&export_onnx_bytes(&p_mf, DEFAULT_ONNX_OPSET).expect("mf onnx"))
        .expect("inspect");
    assert!(sum.op_types.contains(&"Where".to_string()));

    // 21. Roll
    let p_roll = make_single_op_program(
        &[("x", vec![2, 4], DType::F32)],
        IrOp::Roll {
            input: 0,
            shifts: vec![-1, 2],
            dims: vec![0, 1],
        },
        vec![2, 4],
        DType::F32,
    );
    assert_json_roundtrip(&p_roll, "roll");
    let (_, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_roll, DEFAULT_ONNX_OPSET).expect("roll onnx"),
    );
    assert_eq!(nodes[0].op_type, "Roll");

    // 22. Flip
    let p_flip = make_single_op_program(
        &[("x", vec![2, 4], DType::F32)],
        IrOp::Flip {
            input: 0,
            dims: vec![1],
        },
        vec![2, 4],
        DType::F32,
    );
    assert_json_roundtrip(&p_flip, "flip");
    let (_, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_flip, DEFAULT_ONNX_OPSET).expect("flip onnx"),
    );
    assert_eq!(nodes[0].op_type, "Flip");

    // 23. RepeatInterleave
    let p_ri = make_single_op_program(
        &[("x", vec![2, 3], DType::F32)],
        IrOp::RepeatInterleave {
            input: 0,
            repeats: 2,
            dim: 1,
        },
        vec![2, 6],
        DType::F32,
    );
    assert_json_roundtrip(&p_ri, "repeat_interleave");
    let (_, nodes) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_ri, DEFAULT_ONNX_OPSET).expect("ri onnx"));
    assert_eq!(nodes[0].op_type, "RepeatInterleave");

    // 24. Addcdiv
    let p_acd = make_single_op_program(
        &[
            ("inp", vec![2, 3], DType::F32),
            ("t1", vec![2, 1], DType::F32),
            ("t2", vec![1, 3], DType::F32),
        ],
        IrOp::Addcdiv {
            input: 0,
            tensor1: 1,
            tensor2: 2,
            value: 0.5,
        },
        vec![2, 3],
        DType::F32,
    );
    assert_json_roundtrip(&p_acd, "addcdiv");
    let sum = inspect_onnx_bytes(&export_onnx_bytes(&p_acd, DEFAULT_ONNX_OPSET).expect("acd onnx"))
        .expect("inspect");
    assert!(sum.op_types.contains(&"Div".to_string()));
    assert!(sum.op_types.contains(&"Mul".to_string()));
    assert!(sum.op_types.contains(&"Add".to_string()));
}

fn make_single_op_program_sym(
    inputs: &[(&str, Vec<usize>, Vec<SymDim>, DType)],
    op: IrOp,
    out_shape: Vec<usize>,
    out_dtype: DType,
) -> ExportedProgram {
    let mut nodes = Vec::new();
    let mut input_ids = Vec::new();
    let mut input_sym_shapes = Vec::new();
    let mut specs = Vec::new();
    for (slot, (name, dims, syms, dt)) in inputs.iter().enumerate() {
        nodes.push(IrNode {
            id: slot,
            op: IrOp::Input(slot),
            shape: Shape::new(dims),
            dtype: *dt,
        });
        input_ids.push(slot);
        input_sym_shapes.push(Some(syms.clone()));
        specs.push(TensorSpec {
            name: (*name).to_string(),
            shape: syms.clone(),
            dtype: *dt,
        });
    }
    let out_id = nodes.len();
    nodes.push(IrNode {
        id: out_id,
        op,
        shape: Shape::new(&out_shape),
        dtype: out_dtype,
    });
    let graph = IrGraph {
        nodes,
        input_sym_shapes,
        input_devices: vec![None; input_ids.len()],
        input_ids,
        output: out_id,
        outputs: vec![out_id],
    };
    export_program(graph, Vec::new(), specs, Vec::new()).expect("export_program")
}

#[test]
fn wave14_adaptive_max_pool2d_3d_and_symbolic_spatial_onnx() {
    // 3D [C, H, W] with [1, 1]: Unsqueeze(axis=0) -> GlobalMaxPool -> Squeeze(axis=0)
    let p_3d_1x1 = make_single_op_program(
        &[("x", vec![3, 4, 4], DType::F32)],
        IrOp::AdaptiveMaxPool2d {
            input: 0,
            output_size: [1, 1],
        },
        vec![3, 1, 1],
        DType::F32,
    );
    let bytes = export_onnx_bytes(&p_3d_1x1, DEFAULT_ONNX_OPSET).expect("3d 1x1 onnx");
    let (opsets, nodes) = parse_nodes_and_domains(&bytes);
    assert_eq!(opsets, vec![("".to_string(), DEFAULT_ONNX_OPSET)]);
    let ops: Vec<&str> = nodes.iter().map(|n| n.op_type.as_str()).collect();
    assert_eq!(
        ops,
        vec!["Constant", "Unsqueeze", "GlobalMaxPool", "Squeeze"]
    );
    let axis_const = &nodes[0].tensor_attrs[0].1;
    assert_eq!(axis_const.dims, vec![1]);
    assert_eq!(axis_const.raw_data, 0i64.to_le_bytes().to_vec());
    assert_eq!(
        nodes[1].inputs,
        vec!["x".to_string(), nodes[0].outputs[0].clone()]
    );
    assert_eq!(nodes[2].inputs, vec![nodes[1].outputs[0].clone()]);
    assert_eq!(
        nodes[3].inputs,
        vec![nodes[2].outputs[0].clone(), nodes[0].outputs[0].clone()]
    );

    // 3D [C, H, W] with [2, 2]: must emit ai.fire::AdaptiveMaxPool2d, never MaxPool
    let p_3d_2x2 = make_single_op_program(
        &[("x", vec![3, 4, 4], DType::F32)],
        IrOp::AdaptiveMaxPool2d {
            input: 0,
            output_size: [2, 2],
        },
        vec![3, 2, 2],
        DType::F32,
    );
    let (opsets, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_3d_2x2, DEFAULT_ONNX_OPSET).expect("3d 2x2 onnx"),
    );
    assert!(opsets.contains(&("ai.fire".to_string(), 1)));
    assert_eq!(nodes.len(), 1);
    assert_eq!(nodes[0].domain, "ai.fire");
    assert_eq!(nodes[0].op_type, "AdaptiveMaxPool2d");

    // 4D with symbolic H or symbolic W (even when example 4 is divisible by 2):
    // must NOT lower to static-stride MaxPool; must emit ai.fire::AdaptiveMaxPool2d!
    for (tag, syms) in [
        (
            "sym_h",
            vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Symbolic("H".into()),
                SymDim::Static(4),
            ],
        ),
        (
            "sym_w",
            vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Symbolic("W".into()),
            ],
        ),
    ] {
        let p_sym = make_single_op_program_sym(
            &[("x", vec![1, 2, 4, 4], syms, DType::F32)],
            IrOp::AdaptiveMaxPool2d {
                input: 0,
                output_size: [2, 2],
            },
            vec![1, 2, 2, 2],
            DType::F32,
        );
        let (opsets, nodes) =
            parse_nodes_and_domains(&export_onnx_bytes(&p_sym, DEFAULT_ONNX_OPSET).expect(tag));
        assert!(opsets.contains(&("ai.fire".to_string(), 1)), "{tag}");
        assert_eq!(nodes.len(), 1, "{tag}");
        assert_eq!(nodes[0].domain, "ai.fire", "{tag}");
        assert_eq!(nodes[0].op_type, "AdaptiveMaxPool2d", "{tag}");
    }

    // 4D with symbolic batch B but STATIC divisible spatial dims [4, 4] -> [2, 2]:
    // safe to lower to standard ONNX MaxPool!
    let p_sym_b = make_single_op_program_sym(
        &[(
            "x",
            vec![2, 2, 4, 4],
            vec![
                SymDim::Symbolic("B".into()),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Static(4),
            ],
            DType::F32,
        )],
        IrOp::AdaptiveMaxPool2d {
            input: 0,
            output_size: [2, 2],
        },
        vec![2, 2, 2, 2],
        DType::F32,
    );
    let (opsets, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_sym_b, DEFAULT_ONNX_OPSET).expect("sym_b onnx"),
    );
    assert_eq!(opsets, vec![("".to_string(), DEFAULT_ONNX_OPSET)]);
    assert_eq!(nodes.len(), 1);
    assert_eq!(nodes[0].op_type, "MaxPool");
    assert!(nodes[0]
        .ints_attrs
        .contains(&("kernel_shape".into(), vec![2, 2])));
    assert!(nodes[0]
        .ints_attrs
        .contains(&("strides".into(), vec![2, 2])));
}

#[test]
fn wave14_affine_grid_dynamic_batch_opset20_onnx() {
    let p_ag = make_single_op_program_sym(
        &[(
            "theta",
            vec![2, 2, 3],
            vec![
                SymDim::Symbolic("B".into()),
                SymDim::Static(2),
                SymDim::Static(3),
            ],
            DType::F32,
        )],
        IrOp::AffineGrid {
            theta: 0,
            size: vec![2, 3, 4, 5],
            align_corners: true,
        },
        vec![2, 4, 5, 2],
        DType::F32,
    );
    let bytes = export_onnx_bytes(&p_ag, 20).expect("ag20 dyn onnx");
    let (opsets, nodes) = parse_nodes_and_domains(&bytes);
    assert_eq!(opsets, vec![("".to_string(), 20)]);

    let shape_n = nodes.iter().find(|n| n.op_type == "Shape").expect("Shape");
    assert_eq!(shape_n.inputs, vec!["theta"]);
    let slice_n = nodes.iter().find(|n| n.op_type == "Slice").expect("Slice");
    assert_eq!(slice_n.inputs[0], shape_n.outputs[0]);
    let concat_n = nodes
        .iter()
        .find(|n| n.op_type == "Concat")
        .expect("Concat");
    assert_eq!(concat_n.inputs[0], slice_n.outputs[0]);
    assert!(concat_n.int_attrs.contains(&("axis".into(), 0)));
    // Tail constant must be [3, 4, 5] (size[1..]) without hardcoded batch N=2.
    let tail_node = nodes
        .iter()
        .find(|n| n.op_type == "Constant" && n.outputs.first() == concat_n.inputs.get(1))
        .expect("tail Constant");
    let tail_t = &tail_node.tensor_attrs[0].1;
    assert_eq!(tail_t.dims, vec![3]);
    let mut expected_tail = Vec::new();
    for v in [3i64, 4, 5] {
        expected_tail.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(tail_t.raw_data, expected_tail);

    let ag_n = nodes
        .iter()
        .find(|n| n.op_type == "AffineGrid")
        .expect("AffineGrid");
    assert!(ag_n.domain.is_empty());
    assert_eq!(
        ag_n.inputs,
        vec!["theta".to_string(), concat_n.outputs[0].clone()]
    );
    assert!(ag_n.int_attrs.contains(&("align_corners".into(), 1)));
}

#[test]
fn wave14_scatter_add_prefix_slice_and_0d_onnx() {
    // 1. Static mismatch: idx [2, 2], src [3, 4] -> Shape(idx) + Slice(src) + ScatterElements
    let p_static = make_single_op_program(
        &[
            ("x", vec![2, 4], DType::F32),
            ("idx", vec![2, 2], DType::I32),
            ("src", vec![3, 4], DType::F32),
        ],
        IrOp::ScatterAdd {
            input: 0,
            dim: 1,
            index: 1,
            src: 2,
        },
        vec![2, 4],
        DType::F32,
    );
    let (opsets, nodes) = parse_nodes_and_domains(
        &export_onnx_bytes(&p_static, DEFAULT_ONNX_OPSET).expect("sa static"),
    );
    assert_eq!(opsets, vec![("".to_string(), DEFAULT_ONNX_OPSET)]);
    let shape_n = nodes.iter().find(|n| n.op_type == "Shape").expect("Shape");
    assert_eq!(shape_n.inputs, vec!["idx"]);
    let slice_n = nodes.iter().find(|n| n.op_type == "Slice").expect("Slice");
    assert_eq!(slice_n.inputs[0], "src");
    assert_eq!(slice_n.inputs[2], shape_n.outputs[0]);
    let se_n = nodes
        .iter()
        .find(|n| n.op_type == "ScatterElements")
        .expect("ScatterElements");
    assert_eq!(
        se_n.inputs,
        vec![
            "x".to_string(),
            "idx".to_string(),
            slice_n.outputs[0].clone()
        ]
    );
    assert!(se_n.str_attrs.contains(&("reduction".into(), "add".into())));

    // 2. Symbolic mismatch: idx [B, 2] and src [S, 2] with identical concrete example [2, 2]
    let p_sym = make_single_op_program_sym(
        &[
            (
                "x",
                vec![2, 4],
                vec![SymDim::Symbolic("B".into()), SymDim::Static(4)],
                DType::F32,
            ),
            (
                "idx",
                vec![2, 2],
                vec![SymDim::Symbolic("B".into()), SymDim::Static(2)],
                DType::I32,
            ),
            (
                "src",
                vec![2, 2],
                vec![SymDim::Symbolic("S".into()), SymDim::Static(2)],
                DType::F32,
            ),
        ],
        IrOp::ScatterAdd {
            input: 0,
            dim: 1,
            index: 1,
            src: 2,
        },
        vec![2, 4],
        DType::F32,
    );
    let (_, nodes_sym) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_sym, DEFAULT_ONNX_OPSET).expect("sa sym"));
    assert!(nodes_sym.iter().any(|n| n.op_type == "Shape"));
    assert!(nodes_sym.iter().any(|n| n.op_type == "Slice"));
    assert!(nodes_sym.iter().any(|n| n.op_type == "ScatterElements"));

    // 3. 0-D scalar ScatterAdd -> Add(input, src), no ScatterElements
    let p_0d = make_single_op_program(
        &[
            ("x", vec![], DType::F32),
            ("idx", vec![], DType::I32),
            ("src", vec![], DType::F32),
        ],
        IrOp::ScatterAdd {
            input: 0,
            dim: 0,
            index: 1,
            src: 2,
        },
        vec![],
        DType::F32,
    );
    let (_, nodes_0d) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_0d, DEFAULT_ONNX_OPSET).expect("sa 0d"));
    assert_eq!(nodes_0d.len(), 1);
    assert_eq!(nodes_0d[0].op_type, "Add");
    assert_eq!(nodes_0d[0].inputs, vec!["x", "src"]);
}

#[test]
fn wave14_0d_cumsum_and_topk_onnx() {
    // 0-D Cumsum -> Identity
    let p_cs = make_single_op_program(
        &[("x", vec![], DType::F32)],
        IrOp::Cumsum { input: 0, dim: 0 },
        vec![],
        DType::F32,
    );
    let (_, nodes_cs) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_cs, DEFAULT_ONNX_OPSET).expect("0d cumsum"));
    assert_eq!(nodes_cs.len(), 1);
    assert_eq!(nodes_cs[0].op_type, "Identity");
    assert_eq!(nodes_cs[0].inputs, vec!["x"]);

    // 0-D Topk(k=1) -> Identity
    let p_tk1 = make_single_op_program(
        &[("x", vec![], DType::F32)],
        IrOp::Topk {
            input: 0,
            k: 1,
            dim: 0,
            largest: true,
        },
        vec![],
        DType::F32,
    );
    let (_, nodes_tk1) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_tk1, DEFAULT_ONNX_OPSET).expect("0d topk1"));
    assert_eq!(nodes_tk1.len(), 1);
    assert_eq!(nodes_tk1[0].op_type, "Identity");
    assert_eq!(nodes_tk1[0].inputs, vec!["x"]);

    // 0-D Topk(k=0) -> empty [0] Constant of node.dtype
    let p_tk0 = make_single_op_program(
        &[("x", vec![], DType::F64)],
        IrOp::Topk {
            input: 0,
            k: 0,
            dim: 0,
            largest: true,
        },
        vec![0],
        DType::F64,
    );
    let (_, nodes_tk0) =
        parse_nodes_and_domains(&export_onnx_bytes(&p_tk0, DEFAULT_ONNX_OPSET).expect("0d topk0"));
    assert_eq!(nodes_tk0.len(), 1);
    assert_eq!(nodes_tk0[0].op_type, "Constant");
    let empty_t = &nodes_tk0[0].tensor_attrs[0].1;
    assert_eq!(empty_t.dims, vec![0]);
    assert_eq!(empty_t.data_type, dtype_to_onnx_elem_type(DType::F64));
    assert!(empty_t.raw_data.is_empty());
}

#[test]
fn wave14_fp8_scalar_and_1d_fill_const_onnx() {
    for (dt, expected_elem, fill_bits, one_bits, zero_bits) in [
        (
            DType::F8E4M3Fn,
            17,
            DType::f32_to_f8e4m3fn_bits(1.5),
            DType::f32_to_f8e4m3fn_bits(1.0),
            DType::f32_to_f8e4m3fn_bits(0.0),
        ),
        (
            DType::F8E5M2,
            19,
            DType::f32_to_f8e5m2_bits(1.5),
            DType::f32_to_f8e5m2_bits(1.0),
            DType::f32_to_f8e5m2_bits(0.0),
        ),
    ] {
        // emit_scalar_const path via MaskedFill
        let p_mf = make_single_op_program(
            &[("x", vec![2, 4], dt), ("mask", vec![2, 4], DType::Bool)],
            IrOp::MaskedFill {
                input: 0,
                mask: 1,
                value: 1.5,
            },
            vec![2, 4],
            dt,
        );
        let (_, nodes_mf) =
            parse_nodes_and_domains(&export_onnx_bytes(&p_mf, DEFAULT_ONNX_OPSET).expect("fp8 mf"));
        let c_node = nodes_mf
            .iter()
            .find(|n| n.op_type == "Constant")
            .expect("scalar const");
        let ct = &c_node.tensor_attrs[0].1;
        assert!(ct.dims.is_empty());
        assert_eq!(ct.data_type, expected_elem);
        assert_eq!(ct.raw_data, vec![fill_bits]);

        // emit_1d_fill_const path via InstanceNorm(weight=None, bias=None)
        let p_in = make_single_op_program(
            &[("x", vec![1, 3, 4, 4], dt)],
            IrOp::InstanceNorm {
                input: 0,
                weight: None,
                bias: None,
                eps: 1e-5,
            },
            vec![1, 3, 4, 4],
            dt,
        );
        let (_, nodes_in) =
            parse_nodes_and_domains(&export_onnx_bytes(&p_in, DEFAULT_ONNX_OPSET).expect("fp8 in"));
        let consts: Vec<&InspectedTensor> = nodes_in
            .iter()
            .filter(|n| n.op_type == "Constant")
            .map(|n| &n.tensor_attrs[0].1)
            .collect();
        assert_eq!(consts.len(), 2);
        assert_eq!(consts[0].dims, vec![3]);
        assert_eq!(consts[0].data_type, expected_elem);
        assert_eq!(consts[0].raw_data, vec![one_bits; 3]);
        assert_eq!(consts[1].dims, vec![3]);
        assert_eq!(consts[1].data_type, expected_elem);
        assert_eq!(consts[1].raw_data, vec![zero_bits; 3]);
    }
}
