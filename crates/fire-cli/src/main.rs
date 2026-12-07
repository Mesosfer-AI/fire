#![forbid(unsafe_code)]
//! CLI and HTTP JSON parity verification server for the Fire Rust migration pipeline.

mod eval;
mod eval_longtail;
mod server;

use std::env;
use std::io::{self, Read};
use std::process::ExitCode;

use serde_json::Value;

use crate::eval::{dispatch_payload, error_envelope};

fn print_usage() {
    eprintln!(
        "Usage:\n  fire-cli eval [--json <payload>]\n  fire-cli serve [--addr 127.0.0.1:18080]"
    );
}

fn run_eval(args: &[String]) -> ExitCode {
    let mut json_arg: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                if let Some(val) = args.get(i + 1) {
                    json_arg = Some(val.clone());
                    i += 2;
                } else {
                    let body = error_envelope("INVALID_ARGUMENT", "Missing value after --json");
                    println!("{body}");
                    return ExitCode::FAILURE;
                }
            }
            other => {
                let body = error_envelope("INVALID_ARGUMENT", &format!("Unknown flag: {other}"));
                println!("{body}");
                return ExitCode::FAILURE;
            }
        }
    }

    let raw = match json_arg {
        Some(s) => s,
        None => {
            let mut buf = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buf) {
                let body = error_envelope("IO_ERROR", &format!("Failed to read stdin: {err}"));
                println!("{body}");
                return ExitCode::FAILURE;
            }
            buf
        }
    };

    let payload = match serde_json::from_str::<Value>(&raw) {
        Ok(val) if val.is_object() => val,
        Ok(_) => {
            println!(
                "{}",
                error_envelope("INVALID_ARGUMENT", "Payload must be a JSON object")
            );
            return ExitCode::FAILURE;
        }
        Err(err) => {
            println!(
                "{}",
                error_envelope("INVALID_ARGUMENT", &format!("Invalid JSON: {err}"))
            );
            return ExitCode::FAILURE;
        }
    };

    let (status, body) = dispatch_payload(&payload);
    println!("{body}");
    if status == 200 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_serve(args: &[String]) -> ExitCode {
    let mut addr = String::from("127.0.0.1:18080");
    let mut host: Option<String> = None;
    let mut port: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--addr" => {
                if let Some(val) = args.get(i + 1) {
                    addr = val.clone();
                    i += 2;
                } else {
                    eprintln!("Missing value after --addr");
                    return ExitCode::FAILURE;
                }
            }
            "--host" => {
                if let Some(val) = args.get(i + 1) {
                    host = Some(val.clone());
                    i += 2;
                } else {
                    eprintln!("Missing value after --host");
                    return ExitCode::FAILURE;
                }
            }
            "--port" => {
                if let Some(val) = args.get(i + 1) {
                    port = Some(val.clone());
                    i += 2;
                } else {
                    eprintln!("Missing value after --port");
                    return ExitCode::FAILURE;
                }
            }
            other => {
                eprintln!("Unknown serve flag: {other}");
                print_usage();
                return ExitCode::FAILURE;
            }
        }
    }

    if host.is_some() || port.is_some() {
        let h = host.unwrap_or_else(|| "127.0.0.1".into());
        let p = port.unwrap_or_else(|| "18080".into());
        addr = format!("{h}:{p}");
    }

    if let Err(err) = server::serve(&addr) {
        eprintln!("Server error on {addr}: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("eval") => run_eval(&args[2..]),
        Some("serve") => run_serve(&args[2..]),
        _ => {
            print_usage();
            ExitCode::FAILURE
        }
    }
}
