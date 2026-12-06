//! Pure safe Rust Safetensors-backed checkpoint bundle serialization (`save_checkpoint` /
//! `load_checkpoint`) with zero pickle and full FFI JSON manifest interoperability.
//!
//! Format:
//! - Standard Hugging Face `.safetensors` container written and read via [`crate::safetensors`].
//! - Tensor leaves are stored as contiguous Safetensors entries (`"t0"`, `"t1"`, ...).
//! - The nested container tree (maps, lists, scalars, non-finite floats, and tensor references
//!   with original device tags) is encoded as UTF-8 JSON inside `__metadata__["__fire_bundle_v1__"]`.
//! - Plain `.safetensors` files lacking `"__fire_bundle_v1__"` load directly as a flat
//!   `CheckpointValue::Map` of all stored tensors.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};
use serde_json::{Map, Number, Value};

use crate::safetensors::{load_safetensors_with_metadata, save_safetensors_with_metadata};

/// Safetensors `"__metadata__"` key storing the UTF-8 JSON bundle manifest.
pub const BUNDLE_METADATA_KEY: &str = "__fire_bundle_v1__";

const FLOAT_TAG_KEY: &str = "__fire_float__";
const TENSOR_TAG_KEY: &str = "__fire_tensor__";
const TUPLE_TAG_KEY: &str = "__fire_tuple__";
const MASKED_TAG_KEY: &str = "__fire_masked__";
const DICT_TAG_KEY: &str = "__fire_dict__";
const DEVICE_FIELD_KEY: &str = "device";

const RESERVED_TAG_KEYS: [&str; 5] = [
    TENSOR_TAG_KEY,
    FLOAT_TAG_KEY,
    TUPLE_TAG_KEY,
    MASKED_TAG_KEY,
    DICT_TAG_KEY,
];

#[inline]
fn is_reserved_tag_key(key: &str) -> bool {
    RESERVED_TAG_KEYS.contains(&key)
}

/// Arbitrary nested checkpoint value serializable without pickle via Fire's Safetensors bundle format.
#[derive(Debug, Clone)]
pub enum CheckpointValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Tensor(Tensor),
    List(Vec<CheckpointValue>),
    Map(BTreeMap<String, CheckpointValue>),
}

// ============================================================================
// Public Rust Checkpoint Bundle API
// ============================================================================

/// Serializes an arbitrary [`CheckpointValue`] tree into a Safetensors-backed Fire bundle at `path`.
pub fn save_checkpoint(path: &Path, value: &CheckpointValue) -> FireResult<()> {
    let mut collected: Vec<(String, &Tensor)> = Vec::new();
    let manifest_val = encode_checkpoint_value(value, &mut collected)?;
    let manifest_json = serde_json::to_string(&manifest_val).map_err(|e| {
        FireError::IoError(format!("Failed to serialize checkpoint manifest JSON: {e}"))
    })?;
    let tensor_refs: Vec<(&str, &Tensor)> = collected
        .iter()
        .map(|(name, t)| (name.as_str(), *t))
        .collect();
    save_checkpoint_from_json_manifest(path, &manifest_json, &tensor_refs)
}

/// Loads a Fire bundle checkpoint (or plain `.safetensors` file) from `path`.
///
/// - When `map_location` is `Some(dev)`, every tensor is loaded strictly onto `dev`.
/// - When `map_location` is `None`, each tensor is restored onto its recorded original device if
///   available on this host, falling back cleanly to [`Device::Cpu`] otherwise.
/// - Plain `.safetensors` files without `"__fire_bundle_v1__"` return `CheckpointValue::Map` of
///   all loaded tensors on `map_location.unwrap_or(Device::Cpu)`.
pub fn load_checkpoint(path: &Path, map_location: Option<Device>) -> FireResult<CheckpointValue> {
    let (manifest_val, _, tensors) = load_bundle_parts(path, map_location)?;
    decode_checkpoint_value(&manifest_val, &tensors)
}

// ============================================================================
// Public FFI / Python JSON Manifest Interop Helpers
// ============================================================================

/// Writes a pre-encoded UTF-8 JSON manifest and its referenced tensors into a Fire Safetensors
/// bundle at `path` (used by `fire-ffi` and Python `fire.save` with zero pickle).
pub fn save_checkpoint_from_json_manifest(
    path: &Path,
    manifest_json: &str,
    tensors: &[(&str, &Tensor)],
) -> FireResult<()> {
    let manifest_val: Value = serde_json::from_str(manifest_json).map_err(|e| {
        FireError::InvalidArgument(format!("Invalid checkpoint manifest JSON: {e}"))
    })?;
    let provided: HashSet<&str> = tensors.iter().map(|&(name, _)| name).collect();
    validate_manifest_for_save(&manifest_val, &provided)?;

    let mut metadata = BTreeMap::new();
    metadata.insert(BUNDLE_METADATA_KEY.to_string(), manifest_json.to_string());
    save_safetensors_with_metadata(path, tensors, &metadata)
}

/// Loads a Fire Safetensors bundle (or plain `.safetensors` file) and returns
/// `(manifest_json, loaded_tensors)` with `map_location` applied (used by `fire-ffi` and Python
/// `fire.load` with zero pickle).
///
/// For plain `.safetensors` files lacking `"__fire_bundle_v1__"`, synthesizes a JSON object
/// mapping every tensor name to `{"__fire_tensor__": name, "device": "<dev>"}`.
pub fn load_checkpoint_to_json_manifest(
    path: &Path,
    map_location: Option<Device>,
) -> FireResult<(String, BTreeMap<String, Tensor>)> {
    let (manifest_val, raw_manifest, tensors) = load_bundle_parts(path, map_location)?;
    let manifest_json = match raw_manifest {
        Some(raw) => raw,
        None => serde_json::to_string(&manifest_val).map_err(|e| {
            FireError::IoError(format!(
                "Failed to serialize synthesized safetensors manifest JSON: {e}"
            ))
        })?,
    };
    Ok((manifest_json, tensors))
}

// ============================================================================
// Internal Manifest Encoding, Validation, and Decoding
// ============================================================================

fn encode_checkpoint_value<'a>(
    value: &'a CheckpointValue,
    tensors: &mut Vec<(String, &'a Tensor)>,
) -> FireResult<Value> {
    match value {
        CheckpointValue::Null => Ok(Value::Null),
        CheckpointValue::Bool(b) => Ok(Value::Bool(*b)),
        CheckpointValue::Int(i) => Ok(Value::Number(Number::from(*i))),
        CheckpointValue::Float(f) => encode_f64(*f),
        CheckpointValue::String(s) => Ok(Value::String(s.clone())),
        CheckpointValue::Tensor(t) => {
            let key = format!("t{}", tensors.len());
            tensors.push((key.clone(), t));
            let mut obj = Map::with_capacity(2);
            obj.insert(TENSOR_TAG_KEY.to_string(), Value::String(key));
            obj.insert(
                DEVICE_FIELD_KEY.to_string(),
                Value::String(t.device().to_string()),
            );
            Ok(Value::Object(obj))
        }
        CheckpointValue::List(items) => {
            let mut arr = Vec::with_capacity(items.len());
            for item in items {
                arr.push(encode_checkpoint_value(item, tensors)?);
            }
            Ok(Value::Array(arr))
        }
        CheckpointValue::Map(map) => {
            if map.keys().any(|k| is_reserved_tag_key(k)) {
                let mut entries = Vec::with_capacity(map.len());
                for (k, v) in map {
                    entries.push(Value::Array(vec![
                        Value::String(k.clone()),
                        encode_checkpoint_value(v, tensors)?,
                    ]));
                }
                let mut obj = Map::with_capacity(1);
                obj.insert(DICT_TAG_KEY.to_string(), Value::Array(entries));
                Ok(Value::Object(obj))
            } else {
                let mut obj = Map::with_capacity(map.len());
                for (k, v) in map {
                    obj.insert(k.clone(), encode_checkpoint_value(v, tensors)?);
                }
                Ok(Value::Object(obj))
            }
        }
    }
}

fn encode_f64(f: f64) -> FireResult<Value> {
    if f.is_nan() {
        return Ok(tagged_float("nan"));
    }
    if f.is_infinite() {
        return Ok(tagged_float(if f.is_sign_positive() {
            "inf"
        } else {
            "-inf"
        }));
    }
    let num = Number::from_f64(f).ok_or_else(|| {
        FireError::InvalidArgument(format!("Failed to encode finite float {f} as JSON number"))
    })?;
    Ok(Value::Number(num))
}

fn tagged_float(tag: &str) -> Value {
    let mut obj = Map::with_capacity(1);
    obj.insert(FLOAT_TAG_KEY.to_string(), Value::String(tag.to_string()));
    Value::Object(obj)
}

fn parse_float_tag(obj: &Map<String, Value>) -> FireResult<Option<f64>> {
    if obj.len() != 1 {
        return Ok(None);
    }
    let Some(val) = obj.get(FLOAT_TAG_KEY) else {
        return Ok(None);
    };
    let tag = val.as_str().ok_or_else(|| {
        FireError::IoError("Checkpoint '__fire_float__' value must be a JSON string".into())
    })?;
    match tag {
        "nan" => Ok(Some(f64::NAN)),
        "inf" => Ok(Some(f64::INFINITY)),
        "-inf" => Ok(Some(f64::NEG_INFINITY)),
        other => Err(FireError::IoError(format!(
            "Invalid checkpoint '__fire_float__' tag '{other}'; expected 'nan', 'inf', or '-inf'"
        ))),
    }
}

fn parse_dict_tag(obj: &Map<String, Value>) -> FireResult<Option<&[Value]>> {
    if obj.len() != 1 {
        return Ok(None);
    }
    let Some(val) = obj.get(DICT_TAG_KEY) else {
        return Ok(None);
    };
    let entries = val.as_array().ok_or_else(|| {
        FireError::IoError("Checkpoint '__fire_dict__' value must be a JSON array".into())
    })?;
    Ok(Some(entries.as_slice()))
}

fn parse_tensor_tag(
    obj: &Map<String, Value>,
    as_io_err: bool,
) -> FireResult<Option<(&str, Option<&str>)>> {
    let Some(tid_val) = obj.get(TENSOR_TAG_KEY) else {
        return Ok(None);
    };
    let only_tensor_keys = obj.len() == 1 || (obj.len() == 2 && obj.contains_key(DEVICE_FIELD_KEY));
    if !only_tensor_keys {
        return Ok(None);
    }
    let make_err = |msg: String| {
        if as_io_err {
            FireError::IoError(msg)
        } else {
            FireError::InvalidArgument(msg)
        }
    };
    let tid = tid_val.as_str().ok_or_else(|| {
        make_err("Checkpoint '__fire_tensor__' value must be a JSON string".into())
    })?;
    let dev = match obj.get(DEVICE_FIELD_KEY) {
        Some(v) => Some(v.as_str().ok_or_else(|| {
            make_err(format!(
                "Checkpoint tensor '{tid}' field 'device' must be a JSON string"
            ))
        })?),
        None => None,
    };
    Ok(Some((tid, dev)))
}

fn validate_manifest_for_save(val: &Value, provided: &HashSet<&str>) -> FireResult<()> {
    match val {
        Value::Array(arr) => {
            for item in arr {
                validate_manifest_for_save(item, provided)?;
            }
            Ok(())
        }
        Value::Object(obj) => {
            if let Some((tid, dev_opt)) = parse_tensor_tag(obj, false)? {
                if !provided.contains(tid) {
                    return Err(FireError::InvalidArgument(format!(
                        "Checkpoint manifest references missing tensor '{tid}'"
                    )));
                }
                if let Some(dev_str) = dev_opt {
                    let _ = Device::parse(dev_str)?;
                }
                return Ok(());
            }
            for child in obj.values() {
                validate_manifest_for_save(child, provided)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn collect_manifest_tensor_refs(
    val: &Value,
    loaded: &BTreeMap<String, Tensor>,
    devices: &mut BTreeMap<String, Device>,
) -> FireResult<()> {
    match val {
        Value::Array(arr) => {
            for item in arr {
                collect_manifest_tensor_refs(item, loaded, devices)?;
            }
            Ok(())
        }
        Value::Object(obj) => {
            if let Some((tid, dev_opt)) = parse_tensor_tag(obj, true)? {
                if !loaded.contains_key(tid) {
                    return Err(FireError::IoError(format!(
                        "Checkpoint manifest references missing tensor '{tid}'"
                    )));
                }
                if let Some(dev_str) = dev_opt {
                    let parsed = Device::parse(dev_str).map_err(|e| {
                        FireError::IoError(format!(
                            "Checkpoint tensor '{tid}' has invalid device '{dev_str}': {e}"
                        ))
                    })?;
                    devices.entry(tid.to_string()).or_insert(parsed);
                }
                return Ok(());
            }
            for child in obj.values() {
                collect_manifest_tensor_refs(child, loaded, devices)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn load_bundle_parts(
    path: &Path,
    map_location: Option<Device>,
) -> FireResult<(Value, Option<String>, BTreeMap<String, Tensor>)> {
    let load_dev = map_location.unwrap_or(Device::Cpu);
    let (mut tensors, metadata) = load_safetensors_with_metadata(path, load_dev)?;

    let Some(manifest_str) = metadata.get(BUNDLE_METADATA_KEY) else {
        let dev_str = load_dev.to_string();
        let mut root = Map::with_capacity(tensors.len());
        for name in tensors.keys() {
            let mut tag = Map::with_capacity(2);
            tag.insert(TENSOR_TAG_KEY.to_string(), Value::String(name.clone()));
            tag.insert(DEVICE_FIELD_KEY.to_string(), Value::String(dev_str.clone()));
            root.insert(name.clone(), Value::Object(tag));
        }
        return Ok((Value::Object(root), None, tensors));
    };

    let manifest_val: Value = serde_json::from_str(manifest_str).map_err(|e| {
        FireError::IoError(format!(
            "Invalid checkpoint bundle manifest JSON in '{}': {e}",
            path.display()
        ))
    })?;

    let mut recorded_devices: BTreeMap<String, Device> = BTreeMap::new();
    collect_manifest_tensor_refs(&manifest_val, &tensors, &mut recorded_devices)?;

    if map_location.is_none() {
        for (tid, target_dev) in recorded_devices {
            if target_dev == Device::Cpu {
                continue;
            }
            let moved_opt = match tensors.get(&tid) {
                Some(cpu_tensor) => match cpu_tensor.to_device(target_dev) {
                    Ok(moved) => Some(moved),
                    Err(FireError::BackendUnavailable(_) | FireError::BackendError(_)) => {
                        // Recorded device is unavailable on this host; fall back cleanly to CPU.
                        None
                    }
                    Err(other) => return Err(other),
                },
                None => None,
            };
            if let Some(moved) = moved_opt {
                tensors.insert(tid, moved);
            }
        }
    }

    Ok((manifest_val, Some(manifest_str.clone()), tensors))
}

fn decode_checkpoint_value(
    val: &Value,
    tensors: &BTreeMap<String, Tensor>,
) -> FireResult<CheckpointValue> {
    match val {
        Value::Null => Ok(CheckpointValue::Null),
        Value::Bool(b) => Ok(CheckpointValue::Bool(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(CheckpointValue::Int(i))
            } else if let Some(f) = n.as_f64() {
                Ok(CheckpointValue::Float(f))
            } else {
                Err(FireError::IoError(format!(
                    "Unsupported JSON number '{n}' in checkpoint manifest"
                )))
            }
        }
        Value::String(s) => Ok(CheckpointValue::String(s.clone())),
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(decode_checkpoint_value(item, tensors)?);
            }
            Ok(CheckpointValue::List(out))
        }
        Value::Object(obj) => {
            if let Some(special_f) = parse_float_tag(obj)? {
                return Ok(CheckpointValue::Float(special_f));
            }
            if let Some((tid, _)) = parse_tensor_tag(obj, true)? {
                let tensor = tensors.get(tid).ok_or_else(|| {
                    FireError::IoError(format!(
                        "Checkpoint manifest references missing tensor '{tid}'"
                    ))
                })?;
                return Ok(CheckpointValue::Tensor(tensor.clone()));
            }
            if let Some(entries) = parse_dict_tag(obj)? {
                let mut map = BTreeMap::new();
                for entry in entries {
                    let pair = entry.as_array().ok_or_else(|| {
                        FireError::IoError(
                            "Checkpoint '__fire_dict__' entry must be a 2-element [key, value] JSON array"
                                .into(),
                        )
                    })?;
                    if pair.len() != 2 {
                        return Err(FireError::IoError(format!(
                            "Checkpoint '__fire_dict__' entry must have 2 elements, got {}",
                            pair.len()
                        )));
                    }
                    let key = match &pair[0] {
                        Value::String(s) => s.clone(),
                        Value::Bool(b) => b.to_string(),
                        Value::Number(n) => n.to_string(),
                        Value::Null => "null".to_string(),
                        other => {
                            return Err(FireError::IoError(format!(
                                "Checkpoint '__fire_dict__' key must be a JSON string or scalar, got {other}"
                            )));
                        }
                    };
                    map.insert(key, decode_checkpoint_value(&pair[1], tensors)?);
                }
                return Ok(CheckpointValue::Map(map));
            }
            let mut map = BTreeMap::new();
            for (k, v) in obj {
                map.insert(k.clone(), decode_checkpoint_value(v, tensors)?);
            }
            Ok(CheckpointValue::Map(map))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use fire_types::DType;

    use super::*;
    use crate::safetensors::save_safetensors;

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_checkpoint_path(tag: &str) -> PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "fire_ckpt_{tag}_{}_{id}.safetensors",
            std::process::id()
        ))
    }

    #[test]
    fn nested_checkpoint_bundle_roundtrip_with_special_floats_and_tensors() {
        let path = temp_checkpoint_path("nested_roundtrip");

        let w = Tensor::from_f32(&[1.0, -2.5, 3.25, 4.5], &[2, 2], Device::Cpu).expect("w");
        let idx = Tensor::from_i64(&[10, 20, 30], &[3], Device::Cpu).expect("idx");
        let cpx = Tensor::from_c64(&[(1.0, -2.0), (3.0, 4.0)], &[2], Device::Cpu).expect("cpx");

        let mut inner = BTreeMap::new();
        inner.insert("weight".to_string(), CheckpointValue::Tensor(w.clone()));
        inner.insert("indices".to_string(), CheckpointValue::Tensor(idx.clone()));
        inner.insert("complex".to_string(), CheckpointValue::Tensor(cpx.clone()));

        let mut root = BTreeMap::new();
        root.insert("epoch".to_string(), CheckpointValue::Int(42));
        root.insert("lr".to_string(), CheckpointValue::Float(1e-3));
        root.insert("nan_val".to_string(), CheckpointValue::Float(f64::NAN));
        root.insert("pos_inf".to_string(), CheckpointValue::Float(f64::INFINITY));
        root.insert(
            "neg_inf".to_string(),
            CheckpointValue::Float(f64::NEG_INFINITY),
        );
        root.insert("flag".to_string(), CheckpointValue::Bool(true));
        root.insert("empty".to_string(), CheckpointValue::Null);
        root.insert(
            "note".to_string(),
            CheckpointValue::String("wave11".to_string()),
        );
        root.insert(
            "list".to_string(),
            CheckpointValue::List(vec![
                CheckpointValue::Int(-7),
                CheckpointValue::Float(2.5),
                CheckpointValue::String("ok".to_string()),
            ]),
        );
        root.insert("state_dict".to_string(), CheckpointValue::Map(inner));

        save_checkpoint(&path, &CheckpointValue::Map(root)).expect("save_checkpoint");
        let loaded = load_checkpoint(&path, None).expect("load_checkpoint");

        let CheckpointValue::Map(loaded_map) = loaded else {
            panic!("expected root Map");
        };
        assert!(matches!(
            loaded_map.get("epoch"),
            Some(CheckpointValue::Int(42))
        ));
        assert!(matches!(
            loaded_map.get("flag"),
            Some(CheckpointValue::Bool(true))
        ));
        assert!(matches!(
            loaded_map.get("empty"),
            Some(CheckpointValue::Null)
        ));
        assert!(matches!(
            loaded_map.get("note"),
            Some(CheckpointValue::String(s)) if s == "wave11"
        ));
        match loaded_map.get("lr") {
            Some(CheckpointValue::Float(v)) => assert!((*v - 1e-3).abs() < 1e-12),
            other => panic!("expected Float lr, got {other:?}"),
        }
        match loaded_map.get("nan_val") {
            Some(CheckpointValue::Float(v)) => assert!(v.is_nan()),
            other => panic!("expected NaN float, got {other:?}"),
        }
        match loaded_map.get("pos_inf") {
            Some(CheckpointValue::Float(v)) => assert!(v.is_infinite() && v.is_sign_positive()),
            other => panic!("expected +inf float, got {other:?}"),
        }
        match loaded_map.get("neg_inf") {
            Some(CheckpointValue::Float(v)) => assert!(v.is_infinite() && v.is_sign_negative()),
            other => panic!("expected -inf float, got {other:?}"),
        }

        let Some(CheckpointValue::Map(sd)) = loaded_map.get("state_dict") else {
            panic!("expected state_dict Map");
        };
        let Some(CheckpointValue::Tensor(lw)) = sd.get("weight") else {
            panic!("expected weight tensor");
        };
        assert_eq!(lw.dims(), &[2, 2]);
        assert_eq!(lw.dtype(), DType::F32);
        assert_eq!(lw.to_f32_vec().expect("lw"), w.to_f32_vec().expect("w"));

        let Some(CheckpointValue::Tensor(lidx)) = sd.get("indices") else {
            panic!("expected indices tensor");
        };
        assert_eq!(lidx.to_i64_vec().expect("lidx"), vec![10, 20, 30]);

        let Some(CheckpointValue::Tensor(lcpx)) = sd.get("complex") else {
            panic!("expected complex tensor");
        };
        assert_eq!(
            lcpx.to_c64_vec().expect("lcpx"),
            vec![(1.0, -2.0), (3.0, 4.0)]
        );

        // Verify explicit map_location = Some(Device::Meta) is strictly honored.
        let meta_loaded = load_checkpoint(&path, Some(Device::Meta)).expect("load meta");
        let CheckpointValue::Map(meta_map) = meta_loaded else {
            panic!("expected meta Map");
        };
        let Some(CheckpointValue::Map(meta_sd)) = meta_map.get("state_dict") else {
            panic!("expected meta state_dict");
        };
        let Some(CheckpointValue::Tensor(mw)) = meta_sd.get("weight") else {
            panic!("expected meta weight");
        };
        assert_eq!(mw.device(), Device::Meta);
        assert_eq!(mw.dims(), &[2, 2]);
        assert_eq!(mw.dtype(), DType::F32);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn plain_safetensors_loads_as_checkpoint_map_and_json_manifest() {
        let path = temp_checkpoint_path("plain_safetensors");
        let t1 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu).expect("t1");
        let t2 = Tensor::from_i32(&[4, 5], &[2], Device::Cpu).expect("t2");
        save_safetensors(&path, &[("alpha", &t1), ("beta", &t2)]).expect("save_safetensors");

        let loaded = load_checkpoint(&path, None).expect("load plain");
        let CheckpointValue::Map(map) = loaded else {
            panic!("expected Map from plain safetensors");
        };
        assert_eq!(map.len(), 2);
        let Some(CheckpointValue::Tensor(la)) = map.get("alpha") else {
            panic!("expected alpha");
        };
        assert_eq!(la.device(), Device::Cpu);
        assert_eq!(la.to_f32_vec().expect("la"), vec![1.0, 2.0, 3.0]);

        let (manifest_json, tensor_map) =
            load_checkpoint_to_json_manifest(&path, Some(Device::Meta)).expect("load manifest");
        let parsed: Value = serde_json::from_str(&manifest_json).expect("valid manifest json");
        assert_eq!(parsed["alpha"]["__fire_tensor__"], "alpha");
        assert_eq!(parsed["beta"]["__fire_tensor__"], "beta");
        assert_eq!(tensor_map["alpha"].device(), Device::Meta);
        assert_eq!(tensor_map["beta"].device(), Device::Meta);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn unavailable_recorded_device_falls_back_to_cpu_unless_explicit_map_location() {
        let path = temp_checkpoint_path("device_fallback");
        let t = Tensor::from_f32(&[9.0, 8.0], &[2], Device::Cpu).expect("t");
        // Simulate a checkpoint saved on an unavailable high CUDA ordinal (`cuda:99`).
        let manifest = r#"{"tensor":{"__fire_tensor__":"t0","device":"cuda:99"},"step":5}"#;
        save_checkpoint_from_json_manifest(&path, manifest, &[("t0", &t)]).expect("save manifest");

        // `map_location = None` falls back gracefully to CPU when `cuda:99` is unavailable.
        let loaded = load_checkpoint(&path, None).expect("fallback to cpu");
        let CheckpointValue::Map(map) = loaded else {
            panic!("expected Map");
        };
        assert!(matches!(map.get("step"), Some(CheckpointValue::Int(5))));
        let Some(CheckpointValue::Tensor(lt)) = map.get("tensor") else {
            panic!("expected tensor");
        };
        assert_eq!(lt.device(), Device::Cpu);
        assert_eq!(lt.to_f32_vec().expect("lt"), vec![9.0, 8.0]);

        // Explicit `map_location = Some(Device::Cuda(99))` strictly fails.
        assert!(matches!(
            load_checkpoint(&path, Some(Device::Cuda(99))),
            Err(FireError::BackendUnavailable(_))
        ));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn json_manifest_validation_rejects_invalid_json_and_missing_tensors() {
        let path = temp_checkpoint_path("invalid_manifest");
        let t = Tensor::from_f32(&[1.0], &[1], Device::Cpu).expect("t");

        assert!(matches!(
            save_checkpoint_from_json_manifest(&path, "{not valid json", &[("t0", &t)]),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            save_checkpoint_from_json_manifest(
                &path,
                r#"{"x":{"__fire_tensor__":"missing","device":"cpu"}}"#,
                &[("t0", &t)],
            ),
            Err(FireError::InvalidArgument(_))
        ));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn reserved_tag_keys_in_user_maps_roundtrip_losslessly_via_fire_dict() {
        let path = temp_checkpoint_path("reserved_keys_roundtrip");
        let real_tensor = Tensor::from_f32(&[3.5, -1.25], &[2], Device::Cpu).expect("tensor");

        // User map mimicking a tensor tag with string values (must NOT be misdecoded as Tensor).
        let mut fake_tensor_map = BTreeMap::new();
        fake_tensor_map.insert(
            "__fire_tensor__".to_string(),
            CheckpointValue::String("t0".to_string()),
        );
        fake_tensor_map.insert(
            "device".to_string(),
            CheckpointValue::String("cpu".to_string()),
        );

        // User map mimicking a float tag with string "nan" (must NOT become Float(NaN)).
        let mut fake_float_map = BTreeMap::new();
        fake_float_map.insert(
            "__fire_float__".to_string(),
            CheckpointValue::String("nan".to_string()),
        );

        // User map containing "__fire_dict__" itself plus nested real tensor and special float.
        let mut nested_dict_map = BTreeMap::new();
        nested_dict_map.insert(
            "__fire_dict__".to_string(),
            CheckpointValue::String("literal_value".to_string()),
        );
        nested_dict_map.insert(
            "__fire_tuple__".to_string(),
            CheckpointValue::List(vec![CheckpointValue::Int(1), CheckpointValue::Int(2)]),
        );
        nested_dict_map.insert("__fire_masked__".to_string(), CheckpointValue::Bool(false));
        nested_dict_map.insert(
            "actual_tensor".to_string(),
            CheckpointValue::Tensor(real_tensor.clone()),
        );
        nested_dict_map.insert(
            "actual_inf".to_string(),
            CheckpointValue::Float(f64::INFINITY),
        );

        let mut root = BTreeMap::new();
        root.insert(
            "real".to_string(),
            CheckpointValue::Tensor(real_tensor.clone()),
        );
        root.insert(
            "fake_tensor".to_string(),
            CheckpointValue::Map(fake_tensor_map),
        );
        root.insert(
            "fake_float".to_string(),
            CheckpointValue::Map(fake_float_map),
        );
        root.insert(
            "nested_reserved".to_string(),
            CheckpointValue::Map(nested_dict_map),
        );

        save_checkpoint(&path, &CheckpointValue::Map(root)).expect("save reserved keys");
        let (manifest_json, _) =
            load_checkpoint_to_json_manifest(&path, None).expect("load manifest");
        let parsed: Value = serde_json::from_str(&manifest_json).expect("valid json");
        assert!(parsed["fake_tensor"].get("__fire_dict__").is_some());
        assert!(parsed["fake_float"].get("__fire_dict__").is_some());
        assert!(parsed["nested_reserved"].get("__fire_dict__").is_some());

        let loaded = load_checkpoint(&path, None).expect("load reserved keys");
        let CheckpointValue::Map(root_map) = loaded else {
            panic!("expected root Map");
        };

        let Some(CheckpointValue::Tensor(rt)) = root_map.get("real") else {
            panic!("expected real Tensor");
        };
        assert_eq!(rt.to_f32_vec().expect("rt"), vec![3.5, -1.25]);

        let Some(CheckpointValue::Map(ft_map)) = root_map.get("fake_tensor") else {
            panic!("expected fake_tensor Map, not Tensor");
        };
        assert!(matches!(
            ft_map.get("__fire_tensor__"),
            Some(CheckpointValue::String(s)) if s == "t0"
        ));
        assert!(matches!(
            ft_map.get("device"),
            Some(CheckpointValue::String(s)) if s == "cpu"
        ));

        let Some(CheckpointValue::Map(ff_map)) = root_map.get("fake_float") else {
            panic!("expected fake_float Map, not Float");
        };
        assert!(matches!(
            ff_map.get("__fire_float__"),
            Some(CheckpointValue::String(s)) if s == "nan"
        ));

        let Some(CheckpointValue::Map(nr_map)) = root_map.get("nested_reserved") else {
            panic!("expected nested_reserved Map");
        };
        assert!(matches!(
            nr_map.get("__fire_dict__"),
            Some(CheckpointValue::String(s)) if s == "literal_value"
        ));
        assert!(matches!(
            nr_map.get("__fire_masked__"),
            Some(CheckpointValue::Bool(false))
        ));
        match nr_map.get("actual_tensor") {
            Some(CheckpointValue::Tensor(at)) => {
                assert_eq!(at.to_f32_vec().expect("at"), vec![3.5, -1.25]);
            }
            other => panic!("expected actual_tensor Tensor, got {other:?}"),
        }
        match nr_map.get("actual_inf") {
            Some(CheckpointValue::Float(v)) => assert!(v.is_infinite() && v.is_sign_positive()),
            other => panic!("expected +inf Float, got {other:?}"),
        }

        let _ = fs::remove_file(&path);
    }
}
