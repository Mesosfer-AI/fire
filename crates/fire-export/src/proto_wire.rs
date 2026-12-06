//! Pure-Rust zero-dependency Protobuf binary wire format encoder and structural reader.
//!
//! Implements the standard Protocol Buffers binary wire specification (`WireType`:
//! `Varint = 0`, `Fixed64 = 1`, `LengthDelimited = 2`, `Fixed32 = 5`) with full bounds
//! and overflow checking and zero panics on malformed or truncated inputs.

use fire_types::{FireError, FireResult};

/// Maximum legal protobuf field number (`2^29 - 1`).
const MAX_FIELD_NUMBER: u32 = (1 << 29) - 1;

/// Upper bound on decoded packed elements per field to prevent runaway allocations on corrupt inputs.
const MAX_PACKED_ELEMENTS: usize = 16 * 1024 * 1024;

/// Protocol Buffers binary wire type identifier (3-bit tag suffix).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WireType {
    /// Base-128 variable-length integer (`int32`, `int64`, `uint32`, `uint64`, `bool`, `enum`).
    Varint = 0,
    /// Little-endian 64-bit value (`fixed64`, `sfixed64`, `double`).
    Fixed64 = 1,
    /// Length-prefixed payload (`string`, `bytes`, embedded messages, packed repeated fields).
    LengthDelimited = 2,
    /// Little-endian 32-bit value (`fixed32`, `sfixed32`, `float`).
    Fixed32 = 5,
}

impl WireType {
    /// Decodes the 3-bit wire type discriminator from a protobuf field tag.
    #[inline]
    pub fn from_u8(raw: u8) -> FireResult<Self> {
        match raw {
            0 => Ok(Self::Varint),
            1 => Ok(Self::Fixed64),
            2 => Ok(Self::LengthDelimited),
            5 => Ok(Self::Fixed32),
            other => Err(FireError::IoError(format!(
                "Unsupported protobuf wire type {other}"
            ))),
        }
    }
}

/// Zero-copy decoded wire payload returned by [`ProtoReader::next_field`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtoField<'a> {
    /// Decoded unsigned 64-bit base-128 varint.
    Varint(u64),
    /// Raw little-endian 8-byte fixed value.
    Fixed64([u8; 8]),
    /// Borrowed slice of a length-delimited payload.
    LengthDelimited(&'a [u8]),
    /// Raw little-endian 4-byte fixed value.
    Fixed32([u8; 4]),
}

impl<'a> ProtoField<'a> {
    /// Extracts a varint value as `u64`.
    #[inline]
    pub fn as_varint(&self) -> FireResult<u64> {
        match *self {
            Self::Varint(v) => Ok(v),
            _ => Err(FireError::IoError(
                "Expected protobuf Varint field".to_string(),
            )),
        }
    }

    /// Extracts a two's-complement signed `i64` varint.
    #[inline]
    pub fn as_i64(&self) -> FireResult<i64> {
        self.as_varint().map(|v| v as i64)
    }

    /// Extracts a two's-complement signed `i32` varint.
    #[inline]
    pub fn as_i32(&self) -> FireResult<i32> {
        self.as_varint().map(|v| v as i32)
    }

    /// Extracts a little-endian `f32` from a `Fixed32` field.
    #[inline]
    pub fn as_f32(&self) -> FireResult<f32> {
        match *self {
            Self::Fixed32(bytes) => Ok(f32::from_le_bytes(bytes)),
            _ => Err(FireError::IoError(
                "Expected protobuf Fixed32 field".to_string(),
            )),
        }
    }

    /// Extracts a little-endian `f64` from a `Fixed64` field.
    #[inline]
    pub fn as_f64(&self) -> FireResult<f64> {
        match *self {
            Self::Fixed64(bytes) => Ok(f64::from_le_bytes(bytes)),
            _ => Err(FireError::IoError(
                "Expected protobuf Fixed64 field".to_string(),
            )),
        }
    }

    /// Extracts a borrowed byte slice from a `LengthDelimited` field.
    #[inline]
    pub fn as_bytes(&self) -> FireResult<&'a [u8]> {
        match *self {
            Self::LengthDelimited(bytes) => Ok(bytes),
            _ => Err(FireError::IoError(
                "Expected protobuf LengthDelimited field".to_string(),
            )),
        }
    }

    /// Extracts a UTF-8 string slice from a `LengthDelimited` field.
    #[inline]
    pub fn as_str(&self) -> FireResult<&'a str> {
        let bytes = self.as_bytes()?;
        std::str::from_utf8(bytes).map_err(|e| {
            FireError::IoError(format!("Protobuf string field is not valid UTF-8: {e}"))
        })
    }

    /// Wraps a `LengthDelimited` payload as a nested [`ProtoReader`].
    #[inline]
    pub fn as_submessage(&self) -> FireResult<ProtoReader<'a>> {
        Ok(ProtoReader::new(self.as_bytes()?))
    }

    /// Decodes a packed repeated `int64` (`LengthDelimited`) payload into `Vec<i64>`.
    pub fn as_packed_i64(&self) -> FireResult<Vec<i64>> {
        let mut reader = ProtoReader::new(self.as_bytes()?);
        let mut out = Vec::new();
        while !reader.is_empty() {
            if out.len() >= MAX_PACKED_ELEMENTS {
                return Err(FireError::IoError(format!(
                    "Packed int64 field exceeds safety cap of {MAX_PACKED_ELEMENTS} elements"
                )));
            }
            let raw = reader.read_varint()?;
            out.push(raw as i64);
        }
        Ok(out)
    }

    /// Decodes a packed repeated `float` (`LengthDelimited`) payload into `Vec<f32>`.
    pub fn as_packed_f32(&self) -> FireResult<Vec<f32>> {
        let bytes = self.as_bytes()?;
        if !bytes.len().is_multiple_of(4) {
            return Err(FireError::IoError(format!(
                "Packed float field length {} is not a multiple of 4",
                bytes.len()
            )));
        }
        let count = bytes.len() / 4;
        if count > MAX_PACKED_ELEMENTS {
            return Err(FireError::IoError(format!(
                "Packed float field length {count} exceeds safety cap {MAX_PACKED_ELEMENTS}"
            )));
        }
        let mut out = Vec::with_capacity(count);
        let (chunks, _) = bytes.as_chunks::<4>();
        for &arr in chunks {
            out.push(f32::from_le_bytes(arr));
        }
        Ok(out)
    }
}

/// Zero-dependency Protocol Buffers binary wire encoder.
#[derive(Debug, Default, Clone)]
pub struct ProtoWriter {
    buf: Vec<u8>,
}

impl ProtoWriter {
    /// Creates an empty wire writer.
    #[inline]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Creates an empty wire writer with preallocated byte capacity.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    /// Returns the encoded bytes accumulated so far.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Consumes the writer and returns the owned encoded byte vector.
    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    /// Number of bytes written so far.
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if no bytes have been written.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    fn write_varint_raw(&mut self, mut value: u64) {
        loop {
            let mut byte = (value & 0x7F) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            self.buf.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    #[inline]
    fn write_tag(&mut self, field_number: u32, wire_type: WireType) {
        let tag = (u64::from(field_number) << 3) | u64::from(wire_type as u8);
        self.write_varint_raw(tag);
    }

    /// Writes an unsigned varint field (`uint64`, `uint32`, `bool`, `enum`).
    pub fn write_varint_field(&mut self, field_number: u32, value: u64) {
        self.write_tag(field_number, WireType::Varint);
        self.write_varint_raw(value);
    }

    /// Writes a signed `int64` / `int32` varint field (standard two's-complement encoding).
    pub fn write_int64_field(&mut self, field_number: u32, value: i64) {
        self.write_varint_field(field_number, value as u64);
    }

    /// Writes a little-endian 32-bit IEEE-754 float field (`WireType::Fixed32`).
    pub fn write_float_field(&mut self, field_number: u32, value: f32) {
        self.write_tag(field_number, WireType::Fixed32);
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Writes a little-endian 64-bit IEEE-754 double field (`WireType::Fixed64`).
    pub fn write_double_field(&mut self, field_number: u32, value: f64) {
        self.write_tag(field_number, WireType::Fixed64);
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Writes a length-delimited raw byte slice field.
    pub fn write_bytes_field(&mut self, field_number: u32, bytes: &[u8]) {
        self.write_tag(field_number, WireType::LengthDelimited);
        self.write_varint_raw(bytes.len() as u64);
        self.buf.extend_from_slice(bytes);
    }

    /// Writes a length-delimited UTF-8 string field.
    pub fn write_string_field(&mut self, field_number: u32, value: &str) {
        self.write_bytes_field(field_number, value.as_bytes());
    }

    /// Writes an already-encoded embedded protobuf message (`&ProtoWriter`, `&[u8]`, `&Vec<u8>`).
    pub fn write_message_field(&mut self, field_number: u32, message: impl AsRef<[u8]>) {
        self.write_bytes_field(field_number, message.as_ref());
    }

    /// Encodes a nested protobuf message via closure `f` and appends it as a length-delimited field.
    pub fn write_message_with<F>(&mut self, field_number: u32, f: F) -> FireResult<()>
    where
        F: FnOnce(&mut ProtoWriter) -> FireResult<()>,
    {
        let mut sub = ProtoWriter::new();
        f(&mut sub)?;
        self.write_bytes_field(field_number, sub.as_bytes());
        Ok(())
    }

    /// Writes a packed repeated `int64` field (`WireType::LengthDelimited`).
    pub fn write_packed_int64_field(&mut self, field_number: u32, values: &[i64]) {
        if values.is_empty() {
            return;
        }
        let mut scratch = ProtoWriter::with_capacity(values.len().saturating_mul(2));
        for &v in values {
            scratch.write_varint_raw(v as u64);
        }
        self.write_bytes_field(field_number, scratch.as_bytes());
    }

    /// Writes a packed repeated `float` field (`WireType::LengthDelimited`).
    pub fn write_packed_float_field(&mut self, field_number: u32, values: &[f32]) {
        if values.is_empty() {
            return;
        }
        let byte_len = values.len().saturating_mul(4);
        self.write_tag(field_number, WireType::LengthDelimited);
        self.write_varint_raw(byte_len as u64);
        self.buf.reserve(byte_len);
        for &v in values {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }
}

impl AsRef<[u8]> for ProtoWriter {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

/// Safe, zero-copy, bounds-checked Protocol Buffers binary wire reader.
#[derive(Debug, Clone, Copy)]
pub struct ProtoReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    /// Creates a new reader over a raw protobuf wire slice.
    #[inline]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Returns `true` when all bytes have been consumed.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    /// Number of unread bytes remaining in the buffer.
    #[inline]
    pub const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Decodes the next base-128 varint with strict truncation and 64-bit overflow checks.
    pub fn read_varint(&mut self) -> FireResult<u64> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;

        loop {
            let Some(&byte) = self.data.get(self.pos) else {
                return Err(FireError::IoError(
                    "Truncated protobuf varint at end of buffer".to_string(),
                ));
            };
            self.pos += 1;

            if shift == 63 {
                // 10th byte may carry only bit 0 (value 0 or 1) and must not have continuation set.
                if (byte & 0x80) != 0 || byte > 1 {
                    return Err(FireError::IoError(
                        "Protobuf varint exceeds 64-bit unsigned range".to_string(),
                    ));
                }
                result |= u64::from(byte) << 63;
                return Ok(result);
            }

            result |= u64::from(byte & 0x7F) << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
    }

    fn read_fixed<const N: usize>(&mut self) -> FireResult<[u8; N]> {
        let end = self.pos.checked_add(N).ok_or_else(|| {
            FireError::IoError("Protobuf fixed field offset overflow".to_string())
        })?;
        let slice = self.data.get(self.pos..end).ok_or_else(|| {
            FireError::IoError(format!(
                "Truncated protobuf {N}-byte fixed field (remaining={})",
                self.remaining()
            ))
        })?;
        let arr: [u8; N] = slice.try_into().map_err(|_| {
            FireError::IoError(format!("Failed to slice {N}-byte protobuf fixed field"))
        })?;
        self.pos = end;
        Ok(arr)
    }

    fn read_length_delimited(&mut self) -> FireResult<&'a [u8]> {
        let len_u64 = self.read_varint()?;
        let len = usize::try_from(len_u64).map_err(|_| {
            FireError::IoError(format!(
                "Protobuf length-delimited size {len_u64} overflows usize"
            ))
        })?;
        let end = self.pos.checked_add(len).ok_or_else(|| {
            FireError::IoError("Protobuf length-delimited offset overflow".to_string())
        })?;
        let slice = self.data.get(self.pos..end).ok_or_else(|| {
            FireError::IoError(format!(
                "Truncated protobuf length-delimited field: declared {len} bytes, remaining {}",
                self.remaining()
            ))
        })?;
        self.pos = end;
        Ok(slice)
    }

    /// Reads the next `(field_number, ProtoField)` pair, or `Ok(None)` at clean EOF.
    pub fn next_field(&mut self) -> FireResult<Option<(u32, ProtoField<'a>)>> {
        if self.is_empty() {
            return Ok(None);
        }

        let tag = self.read_varint()?;
        let wire_raw = (tag & 0x07) as u8;
        let field_u64 = tag >> 3;
        if field_u64 == 0 || field_u64 > u64::from(MAX_FIELD_NUMBER) {
            return Err(FireError::IoError(format!(
                "Invalid protobuf field number {field_u64}"
            )));
        }
        let field_number = field_u64 as u32;
        let wire_type = WireType::from_u8(wire_raw)?;

        let payload = match wire_type {
            WireType::Varint => ProtoField::Varint(self.read_varint()?),
            WireType::Fixed64 => ProtoField::Fixed64(self.read_fixed::<8>()?),
            WireType::LengthDelimited => ProtoField::LengthDelimited(self.read_length_delimited()?),
            WireType::Fixed32 => ProtoField::Fixed32(self.read_fixed::<4>()?),
        };
        Ok(Some((field_number, payload)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_all_wire_types_and_packed_fields() {
        let mut w = ProtoWriter::new();
        w.write_varint_field(1, 9);
        w.write_int64_field(2, -1);
        w.write_float_field(3, 1.5e-5);
        w.write_double_field(4, std::f64::consts::PI);
        w.write_string_field(5, "fire");
        w.write_bytes_field(6, &[0xDE, 0xAD, 0xBE, 0xEF]);
        w.write_packed_int64_field(7, &[2, -1, 4, 0, 128]);
        w.write_packed_float_field(8, &[0.25, -2.5, 42.0]);

        let mut nested = ProtoWriter::new();
        nested.write_string_field(1, "nested_ok");
        nested.write_int64_field(2, 18);
        w.write_message_field(9, &nested);

        let mut r = ProtoReader::new(w.as_bytes());

        let (f1, v1) = r.next_field().expect("f1").expect("some");
        assert_eq!(f1, 1);
        assert_eq!(v1.as_varint().expect("u64"), 9);

        let (f2, v2) = r.next_field().expect("f2").expect("some");
        assert_eq!(f2, 2);
        assert_eq!(v2.as_i64().expect("i64"), -1);

        let (f3, v3) = r.next_field().expect("f3").expect("some");
        assert_eq!(f3, 3);
        assert!((v3.as_f32().expect("f32") - 1.5e-5).abs() < 1e-10);

        let (f4, v4) = r.next_field().expect("f4").expect("some");
        assert_eq!(f4, 4);
        assert!((v4.as_f64().expect("f64") - std::f64::consts::PI).abs() < 1e-12);

        let (f5, v5) = r.next_field().expect("f5").expect("some");
        assert_eq!(f5, 5);
        assert_eq!(v5.as_str().expect("str"), "fire");

        let (f6, v6) = r.next_field().expect("f6").expect("some");
        assert_eq!(f6, 6);
        assert_eq!(v6.as_bytes().expect("bytes"), &[0xDE, 0xAD, 0xBE, 0xEF]);

        let (f7, v7) = r.next_field().expect("f7").expect("some");
        assert_eq!(f7, 7);
        assert_eq!(
            v7.as_packed_i64().expect("packed i64"),
            vec![2, -1, 4, 0, 128]
        );

        let (f8, v8) = r.next_field().expect("f8").expect("some");
        assert_eq!(f8, 8);
        assert_eq!(
            v8.as_packed_f32().expect("packed f32"),
            vec![0.25, -2.5, 42.0]
        );

        let (f9, v9) = r.next_field().expect("f9").expect("some");
        assert_eq!(f9, 9);
        let mut sr = v9.as_submessage().expect("sub");
        let (sf1, sv1) = sr.next_field().expect("sf1").expect("some");
        assert_eq!((sf1, sv1.as_str().expect("s")), (1, "nested_ok"));
        let (sf2, sv2) = sr.next_field().expect("sf2").expect("some");
        assert_eq!((sf2, sv2.as_i64().expect("i")), (2, 18));
        assert!(sr.next_field().expect("sub eof").is_none());

        assert!(r.next_field().expect("eof").is_none());
    }

    #[test]
    fn malformed_and_truncated_inputs_return_err_without_panic() {
        // Truncated varint (continuation bit set on final byte)
        assert!(ProtoReader::new(&[0x08, 0x80]).next_field().is_err());

        // Overlong 11-byte varint
        let overlong = [
            0x08, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x02,
        ];
        assert!(ProtoReader::new(&overlong).next_field().is_err());

        // Length-delimited payload declaring 100 bytes with only 2 present
        assert!(ProtoReader::new(&[0x12, 100, b'a', b'b'])
            .next_field()
            .is_err());

        // Truncated Fixed32
        assert!(ProtoReader::new(&[0x0D, 0x01, 0x02]).next_field().is_err());

        // Truncated Fixed64
        assert!(ProtoReader::new(&[0x09, 0x01, 0x02, 0x03, 0x04])
            .next_field()
            .is_err());

        // Invalid field number 0
        assert!(ProtoReader::new(&[0x00, 0x01]).next_field().is_err());

        // Unsupported wire type 3 (deprecated group start)
        assert!(ProtoReader::new(&[0x0B]).next_field().is_err());
    }
}
