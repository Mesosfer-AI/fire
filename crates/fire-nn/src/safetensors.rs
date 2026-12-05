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
    let dtype = DType::parse(dtype_str)?;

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
