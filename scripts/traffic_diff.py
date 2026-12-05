#!/usr/bin/env python3
"""Deterministic traffic recording, SHA-256 baseline verification, and live comparison."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.server
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{idx}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{idx}: expected JSON object")
        records.append(obj)
    return records


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            f.write("\n")


def deep_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality: distinguishes bool from int/float."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(deep_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(deep_equal(x, y) for x, y in zip(a, b))
    return a == b


def strip_ignored(obj: Any, ignore_fields: set[str], prefix: str = "") -> Any:
    """Remove ignored bare keys or dotted paths recursively."""
    if not ignore_fields:
        return obj
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            dotted = f"{prefix}.{k}" if prefix else k
            if k in ignore_fields or dotted in ignore_fields:
                continue
            out[k] = strip_ignored(v, ignore_fields, dotted)
        return out
    if isinstance(obj, list):
        return [strip_ignored(item, ignore_fields, prefix) for item in obj]
    return obj


def parse_csv_set(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {part.strip() for part in raw.split(",") if part.strip()}


def parse_csv_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip().lower() for part in raw.split(",") if part.strip()]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def split_cmd(cmd: str) -> list[str]:
    tokens = shlex.split(cmd, posix=(os.name != "nt"))
    if os.name == "nt":
        cleaned: list[str] = []
        for tok in tokens:
            if len(tok) >= 2 and ((tok[0] == tok[-1] == '"') or (tok[0] == tok[-1] == "'")):
                cleaned.append(tok[1:-1])
            else:
                cleaned.append(tok)
        return cleaned
    return tokens


def execute_http(
    case: dict[str, Any],
    base_url: str,
    header_names: list[str],
    timeout: float,
) -> dict[str, Any]:
    method = str(case.get("method", "GET")).upper()
    path = str(case.get("path", "/"))
    url = urllib.parse.urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))
    req_headers = {str(k): str(v) for k, v in (case.get("headers") or {}).items()}
    body_val = case.get("body")
    data: bytes | None = None
    if body_val is not None:
        if isinstance(body_val, (dict, list, bool, int, float)):
            data = json.dumps(body_val, ensure_ascii=False).encode("utf-8")
            if not any(k.lower() == "content-type" for k in req_headers):
                req_headers["Content-Type"] = "application/json"
        else:
            data = str(body_val).encode("utf-8")

    req = urllib.request.Request(url=url, data=data, headers=req_headers, method=method)
    parsed_host = (urllib.parse.urlparse(url).hostname or "").lower()
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if parsed_host in ("127.0.0.1", "localhost", "::1")
        else urllib.request.build_opener()
    )
    started = time.perf_counter()
    status = 0
    resp_headers_raw: dict[str, str] = {}
    raw_bytes = b""
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = resp.status
            resp_headers_raw = {k.lower(): v for k, v in resp.headers.items()}
            raw_bytes = resp.read()
    except urllib.error.HTTPError as err:
        status = err.code
        resp_headers_raw = {k.lower(): v for k, v in err.headers.items()} if err.headers else {}
        raw_bytes = err.read() if err.fp is not None else b""
    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

    captured_headers = {h: resp_headers_raw[h] for h in header_names if h in resp_headers_raw}
    text = raw_bytes.decode("utf-8", errors="replace")
    result: dict[str, Any] = {
        "status": status,
        "headers": captured_headers,
        "latency_ms": latency_ms,
    }
    try:
        result["body_json"] = json.loads(text)
    except json.JSONDecodeError:
        result["body_text"] = text
    return result


def execute_cli(case: dict[str, Any], cmd: str, timeout: float) -> dict[str, Any]:
    base_argv = split_cmd(cmd)
    case_args = [str(a) for a in (case.get("args") or [])]
    stdin_text = str(case.get("stdin", ""))
    env = os.environ.copy()
    for k, v in (case.get("env") or {}).items():
        env[str(k)] = str(v)

    started = time.perf_counter()
    proc = subprocess.run(
        base_argv + case_args,
        input=stdin_text,
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
    )
    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    result: dict[str, Any] = {
        "returncode": proc.returncode,
        "stderr": proc.stderr,
        "latency_ms": latency_ms,
    }
    try:
        result["body_json"] = json.loads(proc.stdout)
    except json.JSONDecodeError:
        result["body_text"] = proc.stdout
    return result


def compare_observation(
    mode: str,
    expected: dict[str, Any],
    actual: dict[str, Any],
    ignore_fields: set[str],
) -> list[str]:
    diffs: list[str] = []
    if mode == "http":
        if expected.get("status") != actual.get("status"):
            diffs.append(f"status expected={expected.get('status')} actual={actual.get('status')}")
        if expected.get("headers", {}) != actual.get("headers", {}):
            diffs.append(f"headers expected={expected.get('headers')} actual={actual.get('headers')}")
    else:
        if expected.get("returncode") != actual.get("returncode"):
            diffs.append(
                f"returncode expected={expected.get('returncode')} actual={actual.get('returncode')}"
            )
        if expected.get("stderr", "") != actual.get("stderr", ""):
            diffs.append(f"stderr expected={expected.get('stderr')!r} actual={actual.get('stderr')!r}")

    exp_has_json = "body_json" in expected
    act_has_json = "body_json" in actual
    if exp_has_json != act_has_json:
        diffs.append("body format mismatch (json vs text)")
        return diffs
    if exp_has_json:
        exp_norm = strip_ignored(expected["body_json"], ignore_fields)
        act_norm = strip_ignored(actual["body_json"], ignore_fields)
        if not deep_equal(exp_norm, act_norm):
            diffs.append(
                "body_json expected="
                + json.dumps(exp_norm, ensure_ascii=False)
                + " actual="
                + json.dumps(act_norm, ensure_ascii=False)
            )
    elif expected.get("body_text") != actual.get("body_text"):
        diffs.append(
            f"body_text expected={expected.get('body_text')!r} actual={actual.get('body_text')!r}"
        )
    return diffs


def cmd_record(args: argparse.Namespace) -> int:
    cases = load_jsonl(Path(args.cases))
    header_names = parse_csv_list(args.headers)
    recorded: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        case_id = str(case.get("id") or f"case-{idx}")
        if args.mode == "http":
            if not args.base_url:
                raise ValueError("--base-url is required in http mode")
            observed = execute_http(case, args.base_url, header_names, args.timeout)
        else:
            if not args.cmd:
                raise ValueError("--cmd is required in cli mode")
            observed = execute_cli(case, args.cmd, args.timeout)
        recorded.append(
            {
                "id": case_id,
                "mode": args.mode,
                "headers_captured": header_names if args.mode == "http" else [],
                "case": case,
                "expected": observed,
            }
        )

    out_path = Path(args.out)
    write_jsonl(out_path, recorded)
    digest = compute_sha256(out_path)
    sha_path = Path(f"{out_path}.sha256")
    sha_path.write_text(f"{digest}  {out_path.name}\n", encoding="utf-8", newline="\n")
    print(f"Recorded {len(recorded)} cases to {out_path} (sha256: {digest})")
    return 0


def verify_sha256_or_fail(baseline_path: Path) -> str | None:
    sha_path = Path(f"{baseline_path}.sha256")
    if not sha_path.exists():
        return f"Missing baseline checksum file: {sha_path}"
    raw = sha_path.read_text(encoding="utf-8").strip()
    expected_hash = raw.split()[0].lower() if raw else ""
    actual_hash = compute_sha256(baseline_path).lower()
    if expected_hash != actual_hash:
        return (
            f"Baseline integrity check failed for {baseline_path}: "
            f"expected {expected_hash}, got {actual_hash}"
        )
    return None


def cmd_verify(args: argparse.Namespace) -> int:
    baseline_path = Path(args.baseline)
    tamper_err = verify_sha256_or_fail(baseline_path)
    if tamper_err:
        print(f"ERROR: {tamper_err}", file=sys.stderr)
        return 2

    rows = load_jsonl(baseline_path)
    ignore_fields = parse_csv_set(args.ignore_fields)
    passed = 0
    failures: list[dict[str, Any]] = []
    base_latencies: list[float] = []
    rust_latencies: list[float] = []

    for row in rows:
        case_id = str(row.get("id", "unknown"))
        case = row["case"]
        expected = row["expected"]
        header_names = list(row.get("headers_captured") or [])
        base_latencies.append(float(expected.get("latency_ms", 0.0)))

        if args.mode == "http":
            if not args.base_url:
                raise ValueError("--base-url is required in http mode")
            actual = execute_http(case, args.base_url, header_names, args.timeout)
        else:
            if not args.cmd:
                raise ValueError("--cmd is required in cli mode")
            actual = execute_cli(case, args.cmd, args.timeout)

        rust_latencies.append(float(actual.get("latency_ms", 0.0)))
        diffs = compare_observation(args.mode, expected, actual, ignore_fields)
        if not diffs:
            passed += 1
        else:
            failures.append({"id": case_id, "diffs": diffs})

    total = len(rows)
    base_avg = round(sum(base_latencies) / total, 3) if total else 0.0
    rust_avg = round(sum(rust_latencies) / total, 3) if total else 0.0
    base_p95 = round(percentile(base_latencies, 95), 3)
    rust_p95 = round(percentile(rust_latencies, 95), 3)

    summary = {
        "total": total,
        "passed": passed,
        "failed": len(failures),
        "baseline_avg_ms": base_avg,
        "baseline_p95_ms": base_p95,
        "rust_avg_ms": rust_avg,
        "rust_p95_ms": rust_p95,
        "failures": failures,
    }
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Verify {passed}/{total} passed | "
        f"baseline avg={base_avg}ms p95={base_p95}ms | "
        f"rust avg={rust_avg}ms p95={rust_p95}ms"
    )
    for item in failures[:10]:
        print(f"  FAIL [{item['id']}]: " + "; ".join(item["diffs"]), file=sys.stderr)

    if failures:
        return 1
    if args.max_latency_ratio is not None and base_avg > 0 and (rust_avg / base_avg) > args.max_latency_ratio:
        print(
            f"ERROR: Rust avg latency ratio {rust_avg / base_avg:.2f}x exceeds limit {args.max_latency_ratio:.2f}x",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_live_compare(args: argparse.Namespace) -> int:
    cases = load_jsonl(Path(args.cases))
    if not args.allow_mutating:
        mutating = [
            str(c.get("id") or i)
            for i, c in enumerate(cases, start=1)
            if str(c.get("method", "GET")).upper() not in SAFE_HTTP_METHODS
        ]
        if mutating:
            print(
                "ERROR: Refusing mutating HTTP methods without --allow-mutating: "
                + ", ".join(mutating),
                file=sys.stderr,
            )
            return 2

    ignore_fields = parse_csv_set(args.ignore_fields)
    header_names = parse_csv_list(args.headers)

    def run_pair(idx_and_case: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, case = idx_and_case
        cid = str(case.get("id") or f"case-{idx}")
        orig = execute_http(case, args.original_url, header_names, args.timeout)
        rust = execute_http(case, args.rust_url, header_names, args.timeout)
        diffs = compare_observation("http", orig, rust, ignore_fields)
        return {
            "id": cid,
            "diffs": diffs,
            "orig_ms": float(orig.get("latency_ms", 0.0)),
            "rust_ms": float(rust.get("latency_ms", 0.0)),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        results = list(pool.map(run_pair, enumerate(cases, start=1)))

    total = len(results)
    failures = [{"id": r["id"], "diffs": r["diffs"]} for r in results if r["diffs"]]
    passed = total - len(failures)
    orig_ms = [r["orig_ms"] for r in results]
    rust_ms = [r["rust_ms"] for r in results]

    summary = {
        "total": total,
        "passed": passed,
        "failed": len(failures),
        "concurrency": args.concurrency,
        "original_avg_ms": round(sum(orig_ms) / total, 3) if total else 0.0,
        "original_p95_ms": round(percentile(orig_ms, 95), 3),
        "rust_avg_ms": round(sum(rust_ms) / total, 3) if total else 0.0,
        "rust_p95_ms": round(percentile(rust_ms, 95), 3),
        "failures": failures,
    }
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Live-compare {passed}/{total} passed (concurrency={args.concurrency}) | "
        f"orig avg={summary['original_avg_ms']}ms p95={summary['original_p95_ms']}ms | "
        f"rust avg={summary['rust_avg_ms']}ms p95={summary['rust_p95_ms']}ms"
    )
    for item in failures[:10]:
        print(f"  FAIL [{item['id']}]: " + "; ".join(item["diffs"]), file=sys.stderr)
    return 1 if failures else 0


def _make_handler(mode: str) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _respond(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.startswith("/err"):
                self._respond(404, {"error": "not_found"})
                return
            ts = "2026-01-01T00:00:00Z" if mode == "orig" else "2099-12-31T23:59:59Z"
            ok_val: Any = 1 if mode == "buggy" else True
            self._respond(200, {"ok": ok_val, "path": self.path, "timestamp": ts})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            data = json.loads(raw)
            self._respond(201, {"echo": data, "ok": True})

    return Handler


def cmd_self_test(_args: argparse.Namespace) -> int:
    assert not deep_equal(True, 1), "bool must not equal int"
    assert deep_equal({"a": [1, True]}, {"a": [1, True]})

    servers: list[http.server.ThreadingHTTPServer] = []
    urls: dict[str, str] = {}
    for name in ("orig", "match", "buggy"):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(name))
        servers.append(srv)
        urls[name] = f"http://127.0.0.1:{srv.server_port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases_file = root / "cases.jsonl"
            baseline_file = root / "baseline.jsonl"
            write_jsonl(
                cases_file,
                [
                    {"id": "ok", "method": "GET", "path": "/items?q=hello"},
                    {"id": "missing", "method": "GET", "path": "/err"},
                    {"id": "create", "method": "POST", "path": "/items", "body": {"n": 42}},
                ],
            )
            rc = cmd_record(
                argparse.Namespace(
                    mode="http",
                    cases=str(cases_file),
                    out=str(baseline_file),
                    base_url=urls["orig"],
                    cmd=None,
                    headers="content-type",
                    timeout=5.0,
                )
            )
            assert rc == 0 and baseline_file.exists() and Path(f"{baseline_file}.sha256").exists()

            rc_match = cmd_verify(
                argparse.Namespace(
                    mode="http",
                    baseline=str(baseline_file),
                    base_url=urls["match"],
                    cmd=None,
                    ignore_fields="timestamp",
                    max_latency_ratio=None,
                    timeout=5.0,
                    report=None,
                )
            )
            assert rc_match == 0, f"expected verify match=0, got {rc_match}"

            rc_buggy = cmd_verify(
                argparse.Namespace(
                    mode="http",
                    baseline=str(baseline_file),
                    base_url=urls["buggy"],
                    cmd=None,
                    ignore_fields="timestamp",
                    max_latency_ratio=None,
                    timeout=5.0,
                    report=None,
                )
            )
            assert rc_buggy == 1, f"expected verify buggy=1, got {rc_buggy}"

            # Tamper check
            baseline_file.write_text(baseline_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
            rc_tamper = cmd_verify(
                argparse.Namespace(
                    mode="http",
                    baseline=str(baseline_file),
                    base_url=urls["match"],
                    cmd=None,
                    ignore_fields="timestamp",
                    max_latency_ratio=None,
                    timeout=5.0,
                    report=None,
                )
            )
            assert rc_tamper == 2, f"expected tamper check=2, got {rc_tamper}"

            # live-compare safety guard for mutating methods
            rc_unsafe = cmd_live_compare(
                argparse.Namespace(
                    cases=str(cases_file),
                    original_url=urls["orig"],
                    rust_url=urls["match"],
                    ignore_fields="timestamp",
                    headers="content-type",
                    allow_mutating=False,
                    concurrency=2,
                    timeout=5.0,
                    report=None,
                )
            )
            assert rc_unsafe == 2, f"expected mutating guard=2, got {rc_unsafe}"

            # live-compare GET concurrency
            get_cases = root / "gets.jsonl"
            write_jsonl(
                get_cases,
                [{"id": f"g{i}", "method": "GET", "path": f"/items?i={i}"} for i in range(6)],
            )
            rc_live = cmd_live_compare(
                argparse.Namespace(
                    cases=str(get_cases),
                    original_url=urls["orig"],
                    rust_url=urls["match"],
                    ignore_fields="timestamp",
                    headers="content-type",
                    allow_mutating=False,
                    concurrency=4,
                    timeout=5.0,
                    report=None,
                )
            )
            assert rc_live == 0, f"expected live-compare=0, got {rc_live}"

            # CLI mode round-trip
            cli_cases = root / "cli.jsonl"
            cli_base = root / "cli_baseline.jsonl"
            write_jsonl(cli_cases, [{"id": "echo", "args": ["hello"], "stdin": "world"}])
            py_cmd = f'"{sys.executable}" -c "import json,sys; print(json.dumps({{\'arg\':sys.argv[1],\'in\':sys.stdin.read()}}))"'
            assert (
                cmd_record(
                    argparse.Namespace(
                        mode="cli",
                        cases=str(cli_cases),
                        out=str(cli_base),
                        base_url=None,
                        cmd=py_cmd,
                        headers="",
                        timeout=5.0,
                    )
                )
                == 0
            )
            assert (
                cmd_verify(
                    argparse.Namespace(
                        mode="cli",
                        baseline=str(cli_base),
                        base_url=None,
                        cmd=py_cmd,
                        ignore_fields="",
                        max_latency_ratio=None,
                        timeout=5.0,
                        report=None,
                    )
                )
                == 0
            )
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()

    print("ALL SELF-TESTS PASSED")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Traffic recording and parity diff tool")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    rec = sub.add_parser("record", help="Record original behavior into a SHA-256 protected baseline")
    rec.add_argument("--mode", choices=["http", "cli"], required=True)
    rec.add_argument("--cases", required=True)
    rec.add_argument("--out", required=True)
    rec.add_argument("--base-url")
    rec.add_argument("--cmd")
    rec.add_argument("--headers", default="content-type")
    rec.add_argument("--timeout", type=float, default=15.0)
    rec.set_defaults(func=cmd_record)

    ver = sub.add_parser("verify", help="Replay baseline against Rust implementation")
    ver.add_argument("--mode", choices=["http", "cli"], required=True)
    ver.add_argument("--baseline", required=True)
    ver.add_argument("--base-url")
    ver.add_argument("--cmd")
    ver.add_argument("--ignore-fields", default="")
    ver.add_argument("--max-latency-ratio", type=float)
    ver.add_argument("--timeout", type=float, default=15.0)
    ver.add_argument("--report")
    ver.set_defaults(func=cmd_verify)

    live = sub.add_parser("live-compare", help="Compare live HTTP traffic between original and Rust")
    live.add_argument("--cases", required=True)
    live.add_argument("--original-url", required=True)
    live.add_argument("--rust-url", required=True)
    live.add_argument("--ignore-fields", default="")
    live.add_argument("--headers", default="content-type")
    live.add_argument("--allow-mutating", action="store_true")
    live.add_argument("--concurrency", type=int, default=1)
    live.add_argument("--timeout", type=float, default=15.0)
    live.add_argument("--report")
    live.set_defaults(func=cmd_live_compare)

    st = sub.add_parser("self-test", help="Run built-in verification suite")
    st.set_defaults(func=cmd_self_test)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
