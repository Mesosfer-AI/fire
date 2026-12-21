//! Wave 14 dispatch tests covering all synthetic and real-traffic cases.

use std::fs;
use std::path::PathBuf;

use serde_json::Value;

use crate::eval::dispatch_payload;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = (bytes[i + 1] as char).to_digit(16).expect("hex hi") as u8;
                let lo = (bytes[i + 2] as char).to_digit(16).expect("hex lo") as u8;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).expect("utf8")
}

#[test]
fn wave14_all_200_synthetic_and_18_real_traffic_cases_dispatch() {
    let root = workspace_root();
    let synth_path = root.join(".migration/attention_sparse_compiler/synthetic-cases.jsonl");
    let rt_path = root.join(".migration/attention_sparse_compiler/real-traffic-cases.jsonl");

    let synth_raw = fs::read_to_string(&synth_path).expect("read synthetic-cases.jsonl");
    let mut ok_count = 0usize;
    let mut err_count = 0usize;
    for (line_no, line) in synth_raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let entry: Value = serde_json::from_str(line).expect("parse synthetic line");
        let id = entry["id"].as_str().expect("id");
        let body = &entry["body"];
        let (status, resp) = dispatch_payload(body);
        let expect_err = id.contains("_err_");
        if expect_err {
            assert_eq!(
                status,
                400,
                "line {} ({id}): expected HTTP 400, got {status}: {resp}",
                line_no + 1
            );
            assert_eq!(resp["ok"], Value::Bool(false), "{id}: {resp}");
            err_count += 1;
        } else {
            assert_eq!(
                status,
                200,
                "line {} ({id}): expected HTTP 200, got {status}: {resp}",
                line_no + 1
            );
            assert_eq!(resp["ok"], Value::Bool(true), "{id}: {resp}");
            ok_count += 1;
        }
    }
    assert_eq!(ok_count, 173, "expected 173 synthetic 200 cases");
    assert_eq!(err_count, 27, "expected 27 synthetic 400 cases");

    let rt_raw = fs::read_to_string(&rt_path).expect("read real-traffic-cases.jsonl");
    let mut rt_count = 0usize;
    for (line_no, line) in rt_raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let entry: Value = serde_json::from_str(line).expect("parse rt line");
        let id = entry["id"].as_str().expect("id");
        let path = entry["path"].as_str().expect("path");
        let encoded = path.split_once("case=").expect("case= query param").1;
        let decoded = percent_decode(encoded);
        let payload: Value = serde_json::from_str(&decoded).expect("parse GET case JSON");
        let (status, resp) = dispatch_payload(&payload);
        assert_eq!(
            status,
            200,
            "rt line {} ({id}): expected HTTP 200, got {status}: {resp}",
            line_no + 1
        );
        assert_eq!(resp["ok"], Value::Bool(true), "{id}: {resp}");
        rt_count += 1;
    }
    assert_eq!(rt_count, 18, "expected 18 real-traffic GET cases");
}
