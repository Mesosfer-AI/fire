//! Multi-threaded stdlib HTTP/1.1 parity server for `fire-cli serve`.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

use fire_backend::{device_name, igpu_is_available};
use fire_types::Device;
use serde_json::{json, Value};

use crate::eval::{dispatch_payload, error_envelope, utc_now};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(30);

struct HttpRequest {
    method: String,
    target: String,
    body: Vec<u8>,
}

/// Runs the blocking multi-threaded HTTP/1.1 server on `addr` (e.g. `127.0.0.1:18080`).
pub fn serve(addr: &str) -> io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    println!("Fire CLI server listening on http://{addr}");
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                thread::spawn(move || {
                    let _ = handle_connection(stream);
                });
            }
            Err(err) => {
                eprintln!("Accept error: {err}");
            }
        }
    }
    Ok(())
}

fn handle_connection(stream: TcpStream) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

    let writer_stream = stream.try_clone()?;
    let mut reader = BufReader::new(stream);
    let mut writer = writer_stream;

    let req = match read_request(&mut reader) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(msg) => {
            let body = error_envelope("INVALID_ARGUMENT", &msg);
            return write_json_response(&mut writer, 400, &body);
        }
    };

    let (status, resp_body) = route_request(&req);
    write_json_response(&mut writer, status, &resp_body)
}

fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    budget: &mut usize,
) -> Result<String, String> {
    let mut line = Vec::new();
    loop {
        let available = reader.fill_buf().map_err(|e| format!("Read error: {e}"))?;
        if available.is_empty() {
            break;
        }
        let newline_pos = available.iter().position(|&b| b == b'\n');
        let take = newline_pos.map_or(available.len(), |p| p + 1);
        if take > *budget {
            return Err("HTTP headers exceed maximum allowed size".into());
        }
        line.extend_from_slice(&available[..take]);
        reader.consume(take);
        *budget -= take;
        if newline_pos.is_some() {
            break;
        }
    }
    String::from_utf8(line).map_err(|_| "HTTP header is not valid UTF-8".into())
}

fn read_request(reader: &mut BufReader<TcpStream>) -> Result<Option<HttpRequest>, String> {
    let mut header_budget = MAX_HEADER_BYTES;
    let request_line = read_bounded_line(reader, &mut header_budget)?;
    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return Ok(None);
    }

    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| "Malformed HTTP request line: missing method".to_string())?
        .to_ascii_uppercase();
    let target = parts
        .next()
        .ok_or_else(|| "Malformed HTTP request line: missing target".to_string())?
        .to_string();
    let _version = parts
        .next()
        .ok_or_else(|| "Malformed HTTP request line: missing HTTP version".to_string())?;

    let mut content_length: usize = 0;
    loop {
        let line = read_bounded_line(reader, &mut header_budget)?;
        let header = line.trim_end_matches(['\r', '\n']);
        if header.is_empty() {
            break;
        }
        if let Some((name, val)) = header.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = val
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "Invalid Content-Length header".to_string())?;
                if content_length > MAX_BODY_BYTES {
                    return Err(format!(
                        "Request body exceeds limit ({content_length} > {MAX_BODY_BYTES} bytes)"
                    ));
                }
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("Failed to read HTTP body: {e}"))?;
    }

    Ok(Some(HttpRequest {
        method,
        target,
        body,
    }))
}

fn route_request(req: &HttpRequest) -> (u16, Value) {
    let (path, query) = req
        .target
        .split_once('?')
        .map_or((req.target.as_str(), ""), |(p, q)| (p, q));

    match (req.method.as_str(), path) {
        ("GET", "/health") => (
            200,
            json!({
                "ok": true,
                "status": "healthy",
                "backend_meta": {
                    "engine": "fire",
                    "igpu_available": igpu_is_available(),
                    "cpu_device": device_name(Device::Cpu),
                    "igpu_device": device_name(Device::Igpu),
                },
                "timestamp": utc_now(),
            }),
        ),
        ("GET", "/eval") => {
            let raw_case = extract_query_param(query, "case").unwrap_or_default();
            match serde_json::from_str::<Value>(&raw_case) {
                Ok(val) if val.is_object() => dispatch_payload(&val),
                Ok(_) => (
                    400,
                    error_envelope("INVALID_ARGUMENT", "Payload must be a JSON object"),
                ),
                Err(err) => (
                    400,
                    error_envelope("INVALID_ARGUMENT", &format!("Invalid JSON: {err}")),
                ),
            }
        }
        ("POST", "/eval") => {
            let raw = if req.body.is_empty() {
                "{}"
            } else {
                match std::str::from_utf8(&req.body) {
                    Ok(s) => s,
                    Err(_) => {
                        return (
                            400,
                            error_envelope("INVALID_ARGUMENT", "Request body is not valid UTF-8"),
                        )
                    }
                }
            };
            match serde_json::from_str::<Value>(raw) {
                Ok(val) if val.is_object() => dispatch_payload(&val),
                Ok(_) => (
                    400,
                    error_envelope("INVALID_ARGUMENT", "Payload must be a JSON object"),
                ),
                Err(err) => (
                    400,
                    error_envelope("INVALID_ARGUMENT", &format!("Invalid JSON: {err}")),
                ),
            }
        }
        _ => (
            404,
            error_envelope("UNKNOWN_OP", &format!("Unknown path: {path}")),
        ),
    }
}

fn extract_query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if percent_decode(k).as_deref() == Some(key) {
            return percent_decode(v);
        }
    }
    None
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(input: &str) -> Option<String> {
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
                let hi = hex_val(bytes[i + 1])?;
                let lo = hex_val(bytes[i + 2])?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b'%' => return None,
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok()
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    }
}

fn write_json_response(writer: &mut TcpStream, status: u16, body: &Value) -> io::Result<()> {
    let payload = body.to_string();
    let header = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reason_phrase(status),
        payload.len()
    );
    writer.write_all(header.as_bytes())?;
    writer.write_all(payload.as_bytes())?;
    writer.flush()
}
