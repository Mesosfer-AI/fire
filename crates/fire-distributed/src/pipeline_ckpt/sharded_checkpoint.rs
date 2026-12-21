//! Sharded distributed Safetensors checkpointing and JSON index serialization.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fire_nn::{load_safetensors, load_safetensors_with_metadata, save_safetensors_with_metadata};
use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};

use crate::collectives::barrier;
use crate::group::ProcessGroup;

const CHECKPOINT_INDEX_FILENAME: &str = "checkpoint_index.json";

/// Metadata stored in `checkpoint_index.json` describing a sharded Safetensors checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardedCheckpointMetadata {
    /// Total number of rank shards in the checkpoint.
    pub world_size: usize,
    /// Mapping from tensor name to the sorted list of rank indices holding shards of that tensor.
    pub tensor_shard_map: BTreeMap<String, Vec<usize>>,
}

#[inline]
fn shard_filename(rank: usize, world_size: usize) -> String {
    format!("rank_{rank:04}_of_{world_size:04}.safetensors")
}

fn push_json_escaped_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn serialize_checkpoint_index_json(meta: &ShardedCheckpointMetadata) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"world_size\": {},", meta.world_size);
    out.push_str("  \"shards\": [");
    for r in 0..meta.world_size {
        if r > 0 {
            out.push(',');
        }
        out.push_str("\n    ");
        push_json_escaped_string(&mut out, &shard_filename(r, meta.world_size));
    }
    if meta.world_size > 0 {
        out.push_str("\n  ");
    }
    out.push_str("],\n");
    out.push_str("  \"weight_map\": {");
    for (idx, (name, ranks)) in meta.tensor_shard_map.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("\n    ");
        push_json_escaped_string(&mut out, name);
        out.push_str(": [");
        for (ri, &r) in ranks.iter().enumerate() {
            if ri > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{r}");
        }
        out.push(']');
    }
    if !meta.tensor_shard_map.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("}\n}\n");
    out
}

enum MiniJson {
    Null,
    Bool,
    UInt(u64),
    Str,
    Array(Vec<MiniJson>),
    Object(BTreeMap<String, MiniJson>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> FireResult<()> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(other) => Err(FireError::IoError(format!(
                "Invalid checkpoint index JSON at byte {}: expected '{}', found '{}'",
                self.pos, expected as char, other as char
            ))),
            None => Err(FireError::IoError(format!(
                "Unexpected EOF in checkpoint index JSON: expected '{}'",
                expected as char
            ))),
        }
    }

    fn parse_value(&mut self) -> FireResult<MiniJson> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| {
            FireError::IoError("Unexpected EOF while parsing checkpoint index JSON".into())
        })?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(|_| MiniJson::Str),
            b'0'..=b'9' => self.parse_uint().map(MiniJson::UInt),
            b't' => self.parse_literal(b"true", MiniJson::Bool),
            b'f' => self.parse_literal(b"false", MiniJson::Bool),
            b'n' => self.parse_literal(b"null", MiniJson::Null),
            other => Err(FireError::IoError(format!(
                "Unexpected character '{}' at byte {} in checkpoint index JSON",
                other as char, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: MiniJson) -> FireResult<MiniJson> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(FireError::IoError(format!(
                "Invalid JSON literal at byte {} in checkpoint index JSON",
                self.pos
            )))
        }
    }

    fn parse_uint(&mut self) -> FireResult<u64> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| {
            FireError::IoError(format!(
                "Invalid UTF-8 integer in checkpoint index JSON: {e}"
            ))
        })?;
        s.parse::<u64>().map_err(|e| {
            FireError::IoError(format!(
                "Invalid integer '{s}' in checkpoint index JSON: {e}"
            ))
        })
    }

    fn parse_hex4(&mut self) -> FireResult<u16> {
        let slice = self.bytes.get(self.pos..self.pos + 4).ok_or_else(|| {
            FireError::IoError("Truncated \\uXXXX escape in checkpoint index JSON".into())
        })?;
        let s = std::str::from_utf8(slice)
            .map_err(|e| FireError::IoError(format!("Invalid UTF-8 in \\uXXXX escape: {e}")))?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|e| FireError::IoError(format!("Invalid hex in \\u{s}: {e}")))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> FireResult<String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or_else(|| {
                    FireError::IoError("Truncated escape in checkpoint index JSON".into())
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(FireError::IoError(
                                    "Unpaired UTF-16 high surrogate in checkpoint index JSON"
                                        .into(),
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(FireError::IoError(
                                    "Invalid UTF-16 low surrogate in checkpoint index JSON".into(),
                                ));
                            }
                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(cp).ok_or_else(|| {
                                FireError::IoError(
                                    "Invalid Unicode scalar value in checkpoint index JSON".into(),
                                )
                            })?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                FireError::IoError(
                                    "Invalid Unicode escape in checkpoint index JSON".into(),
                                )
                            })?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(FireError::IoError(format!(
                            "Invalid escape '\\{}' in checkpoint index JSON",
                            other as char
                        )));
                    }
                }
            } else {
                // Consume a full valid UTF-8 scalar value from the remaining input.
                let rem = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|e| {
                    FireError::IoError(format!("Invalid UTF-8 in checkpoint index JSON: {e}"))
                })?;
                let ch = rem
                    .chars()
                    .next()
                    .ok_or_else(|| FireError::IoError("Unexpected EOF in JSON string".into()))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(FireError::IoError(
            "Unterminated string in checkpoint index JSON".into(),
        ))
    }

    fn parse_array(&mut self) -> FireResult<MiniJson> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(MiniJson::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(MiniJson::Array(items));
                }
                _ => {
                    return Err(FireError::IoError(format!(
                        "Expected ',' or ']' at byte {} in checkpoint index JSON",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self) -> FireResult<MiniJson> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(MiniJson::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(MiniJson::Object(map));
                }
                _ => {
                    return Err(FireError::IoError(format!(
                        "Expected ',' or '}}' at byte {} in checkpoint index JSON",
                        self.pos
                    )));
                }
            }
        }
    }
}

fn parse_checkpoint_index_json(src: &str) -> FireResult<ShardedCheckpointMetadata> {
    let mut parser = JsonParser::new(src);
    let root = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(FireError::IoError(format!(
            "Trailing bytes at {} in checkpoint index JSON",
            parser.pos
        )));
    }
    let MiniJson::Object(root_map) = root else {
        return Err(FireError::IoError(
            "Checkpoint index JSON root must be an object".into(),
        ));
    };

    let world_size_u64 = match root_map.get("world_size") {
        Some(MiniJson::UInt(v)) => *v,
        _ => {
            return Err(FireError::IoError(
                "Checkpoint index JSON missing unsigned integer 'world_size'".into(),
            ));
        }
    };
    let world_size = usize::try_from(world_size_u64).map_err(|_| {
        FireError::IoError(format!(
            "Checkpoint index world_size {world_size_u64} overflows usize"
        ))
    })?;
    if world_size == 0 {
        return Err(FireError::InvalidArgument(
            "Checkpoint index world_size must be >= 1".into(),
        ));
    }

    let MiniJson::Object(weight_map_obj) = root_map.get("weight_map").ok_or_else(|| {
        FireError::IoError("Checkpoint index JSON missing object 'weight_map'".into())
    })?
    else {
        return Err(FireError::IoError(
            "Checkpoint index JSON 'weight_map' must be an object".into(),
        ));
    };

    let mut tensor_shard_map = BTreeMap::new();
    for (name, val) in weight_map_obj {
        let MiniJson::Array(arr) = val else {
            return Err(FireError::IoError(format!(
                "Checkpoint index 'weight_map[\"{name}\"]' must be an array of rank indices"
            )));
        };
        let mut ranks = Vec::with_capacity(arr.len());
        for elem in arr {
            let MiniJson::UInt(r_u64) = elem else {
                return Err(FireError::IoError(format!(
                    "Checkpoint index 'weight_map[\"{name}\"]' contains non-integer rank index"
                )));
            };
            let r = usize::try_from(*r_u64)
                .map_err(|_| FireError::IoError(format!("Rank index {r_u64} overflows usize")))?;
            if r >= world_size {
                return Err(FireError::OutOfBounds(format!(
                    "Checkpoint index rank {r} for tensor '{name}' out of bounds for world_size {world_size}"
                )));
            }
            ranks.push(r);
        }
        ranks.sort_unstable();
        ranks.dedup();
        tensor_shard_map.insert(name.clone(), ranks);
    }

    Ok(ShardedCheckpointMetadata {
        world_size,
        tensor_shard_map,
    })
}

/// Reads and parses `dir/checkpoint_index.json` into [`ShardedCheckpointMetadata`].
pub fn read_sharded_checkpoint_metadata(dir: &Path) -> FireResult<ShardedCheckpointMetadata> {
    let index_path = dir.join(CHECKPOINT_INDEX_FILENAME);
    let raw = fs::read_to_string(&index_path).map_err(|e| {
        FireError::IoError(format!(
            "Failed to read checkpoint index '{}': {e}",
            index_path.display()
        ))
    })?;
    parse_checkpoint_index_json(&raw)
}

/// Saves `local_tensors` for this rank into `dir/rank_{rank:04}_of_{world_size:04}.safetensors`,
/// synchronizes across `pg`, and writes `dir/checkpoint_index.json` on rank 0.
///
/// Returns this rank's written Safetensors shard path.
pub fn save_sharded_checkpoint(
    dir: &Path,
    pg: &Arc<ProcessGroup>,
    local_tensors: &BTreeMap<String, Tensor>,
) -> FireResult<PathBuf> {
    let rank = pg.rank();
    let world_size = pg.world_size();
    if world_size == 0 {
        return Err(FireError::InvalidArgument(
            "save_sharded_checkpoint requires world_size >= 1".into(),
        ));
    }

    if rank == 0 {
        fs::create_dir_all(dir).map_err(|e| {
            FireError::IoError(format!(
                "Failed to create checkpoint directory '{}': {e}",
                dir.display()
            ))
        })?;
    }
    barrier(pg)?;

    let shard_path = dir.join(shard_filename(rank, world_size));
    let mut entries: Vec<(&str, &Tensor)> = Vec::with_capacity(local_tensors.len());
    for (name, tensor) in local_tensors {
        entries.push((name.as_str(), tensor));
    }
    let mut file_meta = BTreeMap::new();
    file_meta.insert("format".to_string(), "fire_sharded_v1".to_string());
    file_meta.insert("rank".to_string(), rank.to_string());
    file_meta.insert("world_size".to_string(), world_size.to_string());
    save_safetensors_with_metadata(&shard_path, &entries, &file_meta)?;

    barrier(pg)?;

    if rank == 0 {
        let mut tensor_shard_map: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for r in 0..world_size {
            let p = dir.join(shard_filename(r, world_size));
            // Load on Device::Meta to inspect Safetensors headers with zero payload allocation.
            let (meta_tensors, _) = load_safetensors_with_metadata(&p, Device::Meta)?;
            for name in meta_tensors.keys() {
                tensor_shard_map.entry(name.clone()).or_default().push(r);
            }
        }
        let ckpt_meta = ShardedCheckpointMetadata {
            world_size,
            tensor_shard_map,
        };
        let index_json = serialize_checkpoint_index_json(&ckpt_meta);
        let index_path = dir.join(CHECKPOINT_INDEX_FILENAME);
        fs::write(&index_path, index_json.as_bytes()).map_err(|e| {
            FireError::IoError(format!(
                "Failed to write checkpoint index '{}': {e}",
                index_path.display()
            ))
        })?;
    }

    barrier(pg)?;
    Ok(shard_path)
}

/// Loads this rank's Safetensors shard from `dir/rank_{rank:04}_of_{world_size:04}.safetensors`
/// onto `device`, validating the checkpoint index and shard count.
pub fn load_sharded_checkpoint(
    dir: &Path,
    pg: &Arc<ProcessGroup>,
    device: Device,
) -> FireResult<BTreeMap<String, Tensor>> {
    let rank = pg.rank();
    let world_size = pg.world_size();

    let index_path = dir.join(CHECKPOINT_INDEX_FILENAME);
    if !index_path.exists() {
        return Err(FireError::IoError(format!(
            "Sharded checkpoint index '{}' does not exist",
            index_path.display()
        )));
    }
    let meta = read_sharded_checkpoint_metadata(dir)?;
    if meta.world_size != world_size {
        return Err(FireError::InvalidArgument(format!(
            "load_sharded_checkpoint: checkpoint world_size ({}) does not match process group world_size ({world_size})",
            meta.world_size
        )));
    }

    let shard_path = dir.join(shard_filename(rank, world_size));
    if !shard_path.exists() {
        return Err(FireError::IoError(format!(
            "Sharded checkpoint file '{}' does not exist",
            shard_path.display()
        )));
    }

    let (tensors, file_meta) = load_safetensors_with_metadata(&shard_path, device)?;
    if let Some(ws_str) = file_meta.get("world_size") {
        let recorded_ws = ws_str.parse::<usize>().map_err(|e| {
            FireError::IoError(format!(
                "Invalid world_size metadata '{ws_str}' in '{}': {e}",
                shard_path.display()
            ))
        })?;
        if recorded_ws != world_size {
            return Err(FireError::InvalidArgument(format!(
                "Shard '{}' recorded world_size {recorded_ws}, expected {world_size}",
                shard_path.display()
            )));
        }
    }
    if let Some(rank_str) = file_meta.get("rank") {
        let recorded_rank = rank_str.parse::<usize>().map_err(|e| {
            FireError::IoError(format!(
                "Invalid rank metadata '{rank_str}' in '{}': {e}",
                shard_path.display()
            ))
        })?;
        if recorded_rank != rank {
            return Err(FireError::InvalidArgument(format!(
                "Shard '{}' recorded rank {recorded_rank}, expected {rank}",
                shard_path.display()
            )));
        }
    }
    Ok(tensors)
}

/// Consolidates all rank shards referenced by `dir/checkpoint_index.json` into a single
/// Safetensors file at `output_file` and returns the consolidated tensor map.
///
/// Tensors present across multiple shards are concatenated along dim 0 in ascending rank order
/// `0..world_size`; tensors unique to a single shard are copied verbatim.
pub fn consolidate_sharded_checkpoint(
    dir: &Path,
    output_file: &Path,
    device: Device,
) -> FireResult<BTreeMap<String, Tensor>> {
    let meta = read_sharded_checkpoint_metadata(dir)?;
    let world_size = meta.world_size;

    let mut per_rank_shards: Vec<BTreeMap<String, Tensor>> = Vec::with_capacity(world_size);
    for r in 0..world_size {
        let shard_path = dir.join(shard_filename(r, world_size));
        if !shard_path.exists() {
            return Err(FireError::IoError(format!(
                "Missing checkpoint shard '{}' during consolidation",
                shard_path.display()
            )));
        }
        per_rank_shards.push(load_safetensors(&shard_path, device)?);
    }

    let mut consolidated = BTreeMap::new();
    for (name, shard_ranks) in &meta.tensor_shard_map {
        let mut owned_parts: Vec<Tensor> = Vec::with_capacity(shard_ranks.len());
        for &r in shard_ranks {
            let shard_map = per_rank_shards.get(r).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "Shard rank {r} out of bounds for world_size {world_size}"
                ))
            })?;
            let tensor = shard_map.get(name).ok_or_else(|| {
                FireError::IoError(format!(
                    "Tensor '{name}' listed for rank {r} in checkpoint_index.json is missing from shard file"
                ))
            })?;
            owned_parts.push(tensor.clone());
        }

        let merged = match owned_parts.len() {
            0 => continue,
            1 => owned_parts.remove(0),
            _ => {
                let first_rank = owned_parts[0].rank();
                if first_rank == 0 {
                    let unsqueezed: Vec<Tensor> = owned_parts
                        .iter()
                        .map(|t| t.unsqueeze(0))
                        .collect::<FireResult<Vec<_>>>()?;
                    let refs: Vec<&Tensor> = unsqueezed.iter().collect();
                    Tensor::cat(&refs, 0)?
                } else {
                    let refs: Vec<&Tensor> = owned_parts.iter().collect();
                    Tensor::cat(&refs, 0)?
                }
            }
        };
        consolidated.insert(name.clone(), merged);
    }

    if let Some(parent) = output_file.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                FireError::IoError(format!(
                    "Failed to create output directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }
    }

    let mut save_entries: Vec<(&str, &Tensor)> = Vec::with_capacity(consolidated.len());
    for (name, tensor) in &consolidated {
        save_entries.push((name.as_str(), tensor));
    }
    let mut out_meta = BTreeMap::new();
    out_meta.insert("format".to_string(), "fire_consolidated_v1".to_string());
    out_meta.insert("source_world_size".to_string(), world_size.to_string());
    save_safetensors_with_metadata(output_file, &save_entries, &out_meta)?;

    Ok(consolidated)
}
