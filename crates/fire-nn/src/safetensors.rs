//! Pure safe Rust reader and writer for the Hugging Face Safetensors binary format.
//!
//! Layout:
//! - `[0..8]`: little-endian `u64` JSON header byte length `N`
//! - `[8..8+N]`: UTF-8 JSON object mapping tensor names to `{dtype, shape, data_offsets}`
//! - `[8+N..]`: contiguous raw little-endian tensor payloads referenced by `[start, end]`

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::{Map, Value};

/// Maximum JSON header size accepted by the Safetensors specification (100 MiB).
const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;

/// Serializes named tensors into a Hugging Face `.safetensors` file.
pub fn save_safetensors(path: &Path, tensors: &[(&str, &Tensor)]) -> FireResult<()> {
    save_safetensors_with_metadata(path, tensors, &BTreeMap::new())
}

/// Serializes named tensors along with optional `"__metadata__"` string pairs into a `.safetensors` file.
pub fn save_safetensors_with_metadata(
    path: &Path,
    tensors: &[(&str, &Tensor)],
    metadata: &BTreeMap<String, String>,
) -> FireResult<()> {
    let mut header = Map::new();
    let mut payload = Vec::new();
    let mut seen = HashSet::with_capacity(tensors.len());

    if !metadata.is_empty() {
        let mut meta_obj = Map::with_capacity(metadata.len());
        for (k, v) in metadata {
            meta_obj.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), Value::Object(meta_obj));
    }

    for &(name, tensor) in tensors {
        if name == "__metadata__" {
            return Err(FireError::InvalidArgument(
                "Tensor name '__metadata__' is reserved by the Safetensors spec".to_string(),
            ));
        }
        if !seen.insert(name) {
            return Err(FireError::InvalidArgument(format!(
                "Duplicate tensor name '{name}' in save_safetensors"
            )));
        }
        if tensor.device() == Device::Meta {
            return Err(FireError::InvalidArgument(format!(
                "Cannot serialize Meta tensor '{name}' to safetensors"
            )));
        }

        let raw_bytes = tensor.to_bytes()?;
        let expected_bytes = tensor
            .numel()
            .checked_mul(tensor.dtype().byte_size())
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("Tensor '{name}' byte size overflow"))
            })?;
        if raw_bytes.len() != expected_bytes {
            return Err(FireError::BackendError(format!(
                "Tensor '{name}' serialized to {} bytes, expected {expected_bytes}",
                raw_bytes.len()
            )));
        }

        let start = payload.len();
        payload.extend_from_slice(&raw_bytes);
        let end = payload.len();

        let shape_vals: Vec<Value> = tensor
            .dims()
            .iter()
            .map(|&d| Value::from(d as u64))
            .collect();
        let mut entry = Map::new();
        entry.insert(
            "dtype".to_string(),
            Value::String(tensor.dtype().safetensors_name().to_string()),
        );
        entry.insert("shape".to_string(), Value::Array(shape_vals));
        entry.insert(
            "data_offsets".to_string(),
            Value::Array(vec![Value::from(start as u64), Value::from(end as u64)]),
        );
        header.insert(name.to_string(), Value::Object(entry));
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header)).map_err(|e| {
        FireError::IoError(format!("Failed to serialize safetensors JSON header: {e}"))
    })?;
    if header_bytes.len() > MAX_HEADER_BYTES {
        return Err(FireError::IoError(format!(
            "Safetensors header exceeds {MAX_HEADER_BYTES} bytes"
        )));
    }

    let file = File::create(path)
        .map_err(|e| FireError::IoError(format!("Failed to create '{}': {e}", path.display())))?;
    let mut writer = BufWriter::new(file);
    let header_len_bytes = (header_bytes.len() as u64).to_le_bytes();
    writer
        .write_all(&header_len_bytes)
        .and_then(|()| writer.write_all(&header_bytes))
        .and_then(|()| writer.write_all(&payload))
        .and_then(|()| writer.flush())
        .map_err(|e| FireError::IoError(format!("Failed to write '{}': {e}", path.display())))?;

    Ok(())
}

/// Loads all tensors from a `.safetensors` file onto `device` with full bounds validation.
pub fn load_safetensors(path: &Path, device: Device) -> FireResult<BTreeMap<String, Tensor>> {
    let (tensors, _) = load_safetensors_with_metadata(path, device)?;
    Ok(tensors)
}

/// Loads all tensors and optional `"__metadata__"` string entries from a `.safetensors` file.
pub fn load_safetensors_with_metadata(
    path: &Path,
    device: Device,
) -> FireResult<(BTreeMap<String, Tensor>, BTreeMap<String, String>)> {
    let raw = fs::read(path)
        .map_err(|e| FireError::IoError(format!("Failed to read '{}': {e}", path.display())))?;

    let len_bytes: [u8; 8] = raw
        .get(0..8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| {
            FireError::IoError(format!(
                "Safetensors file '{}' is truncated (< 8 bytes)",
                path.display()
            ))
        })?;
    let header_len_u64 = u64::from_le_bytes(len_bytes);
    let header_len = usize::try_from(header_len_u64).map_err(|_| {
        FireError::IoError(format!(
            "Safetensors header length {header_len_u64} overflows usize"
        ))
    })?;
    if header_len > MAX_HEADER_BYTES {
        return Err(FireError::IoError(format!(
            "Safetensors header length {header_len} exceeds spec limit {MAX_HEADER_BYTES}"
        )));
    }

    let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
        FireError::IoError("Safetensors header length arithmetic overflow".to_string())
    })?;
    let header_slice = raw.get(8..data_start).ok_or_else(|| {
        FireError::IoError(format!(
            "Safetensors header length {header_len} exceeds file length {}",
            raw.len()
        ))
    })?;
    let data_section = raw.get(data_start..).ok_or_else(|| {
        FireError::IoError("Safetensors data section starts past end of file".to_string())
    })?;

    let header_str = std::str::from_utf8(header_slice)
        .map_err(|e| FireError::IoError(format!("Safetensors header is not valid UTF-8: {e}")))?;
    let header_val: Value = serde_json::from_str(header_str)
        .map_err(|e| FireError::IoError(format!("Invalid safetensors JSON header: {e}")))?;
    let header_map = header_val.as_object().ok_or_else(|| {
        FireError::IoError("Safetensors JSON header root must be an object".to_string())
    })?;

    let mut out = BTreeMap::new();
    let mut metadata = BTreeMap::new();
    for (name, entry) in header_map {
        if name == "__metadata__" {
            let meta_obj = entry.as_object().ok_or_else(|| {
                FireError::IoError("Safetensors '__metadata__' entry must be a JSON object".into())
            })?;
            for (k, v) in meta_obj {
                let val_str = v.as_str().ok_or_else(|| {
                    FireError::IoError(format!(
                        "Safetensors '__metadata__' value for '{k}' must be a JSON string"
                    ))
                })?;
                metadata.insert(k.clone(), val_str.to_string());
            }
            continue;
        }
        let tensor = parse_tensor_entry(name, entry, data_section, device)?;
        out.insert(name.clone(), tensor);
    }

    Ok((out, metadata))
}

fn parse_safetensors_dtype(dtype_str: &str) -> FireResult<DType> {
    match dtype_str {
        "F64" => Ok(DType::F64),
        "F32" => Ok(DType::F32),
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        "F8_E4M3" => Ok(DType::F8E4M3Fn),
        "F8_E5M2" => Ok(DType::F8E5M2),
        "I64" => Ok(DType::I64),
        "I32" => Ok(DType::I32),
        "I16" => Ok(DType::I16),
        "I8" => Ok(DType::I8),
        "U64" => Ok(DType::U64),
        "U32" => Ok(DType::U32),
        "U16" => Ok(DType::U16),
        "U8" => Ok(DType::U8),
        "BOOL" => Ok(DType::Bool),
        "C64" => Ok(DType::Complex64),
        "C128" => Ok(DType::Complex128),
        other => DType::parse(other),
    }
}

fn parse_tensor_entry(
    name: &str,
    entry: &Value,
    data_section: &[u8],
    device: Device,
) -> FireResult<Tensor> {
    let obj = entry.as_object().ok_or_else(|| {
        FireError::IoError(format!("Safetensors entry '{name}' must be a JSON object"))
    })?;

    let dtype_str = obj.get("dtype").and_then(Value::as_str).ok_or_else(|| {
        FireError::IoError(format!("Safetensors entry '{name}' missing string 'dtype'"))
    })?;
    let dtype = parse_safetensors_dtype(dtype_str)?;

    let shape_arr = obj.get("shape").and_then(Value::as_array).ok_or_else(|| {
        FireError::IoError(format!("Safetensors entry '{name}' missing array 'shape'"))
    })?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    let mut numel = 1usize;
    for dim_val in shape_arr {
        let dim_u64 = dim_val.as_u64().ok_or_else(|| {
            FireError::IoError(format!(
                "Safetensors entry '{name}' has non-integer or negative shape dim"
            ))
        })?;
        let dim = usize::try_from(dim_u64).map_err(|_| {
            FireError::IoError(format!(
                "Safetensors entry '{name}' shape dim {dim_u64} overflows usize"
            ))
        })?;
        numel = numel.checked_mul(dim).ok_or_else(|| {
            FireError::IoError(format!(
                "Safetensors entry '{name}' shape numel overflows usize"
            ))
        })?;
        shape.push(dim);
    }

    let expected_bytes = numel.checked_mul(dtype.byte_size()).ok_or_else(|| {
        FireError::IoError(format!(
            "Safetensors entry '{name}' byte length overflows usize"
        ))
    })?;

    let offsets_arr = obj
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            FireError::IoError(format!(
                "Safetensors entry '{name}' missing array 'data_offsets'"
            ))
        })?;
    if offsets_arr.len() != 2 {
        return Err(FireError::IoError(format!(
            "Safetensors entry '{name}' data_offsets must have 2 elements, got {}",
            offsets_arr.len()
        )));
    }
    let start_u64 = offsets_arr[0].as_u64().ok_or_else(|| {
        FireError::IoError(format!(
            "Safetensors entry '{name}' data_offsets[0] must be non-negative integer"
        ))
    })?;
    let end_u64 = offsets_arr[1].as_u64().ok_or_else(|| {
        FireError::IoError(format!(
            "Safetensors entry '{name}' data_offsets[1] must be non-negative integer"
        ))
    })?;
    let start = usize::try_from(start_u64).map_err(|_| {
        FireError::IoError(format!(
            "Safetensors entry '{name}' start offset {start_u64} overflows usize"
        ))
    })?;
    let end = usize::try_from(end_u64).map_err(|_| {
        FireError::IoError(format!(
            "Safetensors entry '{name}' end offset {end_u64} overflows usize"
        ))
    })?;

    if start > end || end > data_section.len() {
        return Err(FireError::IoError(format!(
            "Safetensors entry '{name}' data_offsets [{start}, {end}] out of bounds (data_len={})",
            data_section.len()
        )));
    }
    let actual_bytes = end - start;
    if actual_bytes != expected_bytes {
        return Err(FireError::IoError(format!(
            "Safetensors entry '{name}' byte length {actual_bytes} does not match shape/dtype ({expected_bytes})"
        )));
    }

    if device == Device::Meta {
        return Tensor::zeros(&shape, dtype, Device::Meta);
    }

    let slice = data_section.get(start..end).ok_or_else(|| {
        FireError::IoError(format!(
            "Safetensors entry '{name}' slice [{start}..{end}] out of bounds"
        ))
    })?;
    Tensor::from_bytes(slice, &shape, dtype, device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_safetensors_dtype_supports_fp8_and_rejects_unknown() {
        assert_eq!(
            parse_safetensors_dtype("F8_E4M3").expect("F8_E4M3"),
            DType::F8E4M3Fn
        );
        assert_eq!(
            parse_safetensors_dtype("F8_E5M2").expect("F8_E5M2"),
            DType::F8E5M2
        );
        assert_eq!(DType::F8E4M3Fn.safetensors_name(), "F8_E4M3");
        assert_eq!(DType::F8E5M2.safetensors_name(), "F8_E5M2");
        assert_eq!(parse_safetensors_dtype("I16").expect("I16"), DType::I16);
        assert_eq!(parse_safetensors_dtype("U16").expect("U16"), DType::U16);
        assert_eq!(parse_safetensors_dtype("U32").expect("U32"), DType::U32);
        assert_eq!(parse_safetensors_dtype("U64").expect("U64"), DType::U64);
        assert_eq!(DType::I16.safetensors_name(), "I16");
        assert_eq!(DType::U16.safetensors_name(), "U16");
        assert_eq!(DType::U32.safetensors_name(), "U32");
        assert_eq!(DType::U64.safetensors_name(), "U64");
        assert!(matches!(
            parse_safetensors_dtype("F8_UNKNOWN"),
            Err(FireError::DTypeMismatch(_))
        ));
    }

    #[test]
    fn fp8_safetensors_roundtrip_e4m3fn_and_e5m2() {
        let e4_bytes: [u8; 8] = [0x00, 0x80, 0x38, 0xBC, 0x01, 0x08, 0x7E, 0x7F];
        let e5_bytes: [u8; 8] = [0x00, 0x80, 0x3C, 0xBD, 0x04, 0x7B, 0x7C, 0x7F];

        let t_e4 = Tensor::from_bytes(&e4_bytes, &[2, 4], DType::F8E4M3Fn, Device::Cpu)
            .expect("create F8E4M3Fn tensor");
        let t_e5 = Tensor::from_bytes(&e5_bytes, &[4, 2], DType::F8E5M2, Device::Cpu)
            .expect("create F8E5M2 tensor");

        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "fp8_roundtrip_test".to_string());

        let path = std::env::temp_dir().join(format!(
            "fire_safetensors_fp8_roundtrip_{}.safetensors",
            std::process::id()
        ));
        save_safetensors_with_metadata(
            &path,
            &[("weight_e4m3", &t_e4), ("grad_e5m2", &t_e5)],
            &meta,
        )
        .expect("save FP8 safetensors");

        // Verify the JSON header carries canonical Safetensors FP8 dtype tags.
        let raw = fs::read(&path).expect("read written safetensors");
        let header_len = u64::from_le_bytes(
            raw.get(0..8)
                .and_then(|s| s.try_into().ok())
                .expect("header length prefix"),
        ) as usize;
        let header_json: Value =
            serde_json::from_slice(&raw[8..8 + header_len]).expect("parse JSON header");
        assert_eq!(header_json["weight_e4m3"]["dtype"], "F8_E4M3");
        assert_eq!(header_json["grad_e5m2"]["dtype"], "F8_E5M2");

        let (loaded, loaded_meta) =
            load_safetensors_with_metadata(&path, Device::Cpu).expect("load FP8 safetensors");
        assert_eq!(loaded_meta, meta);

        let l_e4 = loaded.get("weight_e4m3").expect("weight_e4m3 present");
        assert_eq!(l_e4.dtype(), DType::F8E4M3Fn);
        assert_eq!(l_e4.dims(), &[2, 4]);
        assert_eq!(l_e4.to_bytes().expect("e4 bytes"), e4_bytes);

        let l_e5 = loaded.get("grad_e5m2").expect("grad_e5m2 present");
        assert_eq!(l_e5.dtype(), DType::F8E5M2);
        assert_eq!(l_e5.dims(), &[4, 2]);
        assert_eq!(l_e5.to_bytes().expect("e5 bytes"), e5_bytes);

        // Verify Meta device loading preserves FP8 dtype and shape without allocating data.
        let meta_loaded = load_safetensors(&path, Device::Meta).expect("load FP8 meta");
        assert_eq!(meta_loaded["weight_e4m3"].dtype(), DType::F8E4M3Fn);
        assert_eq!(meta_loaded["weight_e4m3"].dims(), &[2, 4]);
        assert_eq!(meta_loaded["grad_e5m2"].dtype(), DType::F8E5M2);
        assert_eq!(meta_loaded["grad_e5m2"].dims(), &[4, 2]);

        let _ = fs::remove_file(&path);
    }
}
