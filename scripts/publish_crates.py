"""Validate workspace metadata, package archives, and publish Fire crates in DAG order."""
import argparse, heapq, json, os, re, subprocess, sys, time
from pathlib import Path
from urllib import error as url_err, request as url_req

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None

ROOT = Path(__file__).resolve().parent.parent
MAX_CRATE_BYTES = 10 * 1024 * 1024
USER_AGENT = "fire-ml-release-script (https://github.com/Mesosfer-AI/fire)"
_KW_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,19}$")
_TOK = re.compile(r'"(?:\\.|[^"\\])*"|\'[^\']*\'|#.*')
_INLINE_KV = re.compile(r'([A-Za-z0-9_.-]+)\s*=\s*("(?:\\.|[^"\\])*"|\'[^\']*\'|\[[^\]]*\]|[^,}]+)')
_DOTTED = re.compile(r'"[^"]+"|\'[^\']+\'|[^.]+')


def _set_key(tbl: dict, key: str, value: object) -> None:
    parts = [p.strip().strip("\"'") for p in _DOTTED.findall(key)]
    for part in parts[:-1]:
        tbl = tbl.setdefault(part, {})
    tbl[parts[-1]] = value


def _parse_val(raw: str) -> object:
    v = raw.strip()
    if v.startswith("{") and v.endswith("}"):
        tbl: dict = {}
        for k, rhs in _INLINE_KV.findall(v[1:-1]):
            _set_key(tbl, k, _parse_val(rhs))
        return tbl
    if v.startswith("'") and v.endswith("'"):
        return v[1:-1]
    if v.startswith("[") and v.endswith("]"):
        v = re.sub(r'"(?:\\.|[^"\\])*"|\'([^\']*)\'', lambda m: json.dumps(m.group(1)) if m.group(1) is not None else m.group(0), v)
        v = re.sub(r",\s*\]", "]", v)
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def _loads_toml(text: str) -> dict:
    if tomllib is not None:
        return tomllib.loads(text)
    strip = lambda s: _TOK.sub(lambda m: "" if m.group(0)[0] == "#" else m.group(0), s).strip()
    delta = lambda s: (b := _TOK.sub("", s)).count("[") + b.count("{") - b.count("]") - b.count("}")
    root: dict = {}
    cur, lines = root, iter(text.splitlines())
    for raw in lines:
        if not (line := strip(raw)):
            continue
        if line.startswith("[") and line.endswith("]"):
            is_arr = line.startswith("[[") and line.endswith("]]")
            parts = [p.strip().strip("\"'") for p in _DOTTED.findall(line[1 + is_arr : -1 - is_arr])]
            parent = root
            for part in parts[:-1]:
                parent = parent.setdefault(part, {})
            cur = {} if is_arr else parent.setdefault(parts[-1], {})
            if is_arr:
                parent.setdefault(parts[-1], []).append(cur)
        else:
            k, val = line.split("=", 1)
            depth = delta(val)
            while depth > 0 and (nxt := next(lines, None)) is not None:
                part = strip(nxt)
                val, depth = f"{val} {part}", depth + delta(part)
            _set_key(cur, k, _parse_val(val))
    return root


def validate_and_order(root: Path) -> list[dict]:
    ws = _loads_toml((root / "Cargo.toml").read_text(encoding="utf-8")).get("workspace", {})
    lock_pkgs = _loads_toml((root / "Cargo.lock").read_text(encoding="utf-8")).get("package", [])
    ws_pkg, ws_deps = ws.get("package", {}), ws.get("dependencies", {})
    ws_ver = ws_pkg.get("version")
    errors = [] if isinstance(ws_ver, str) and ws_ver.strip() else ["Missing [workspace.package].version"]
    resolve = lambda pkg, k: ws_pkg.get(k) if isinstance(pkg.get(k), dict) and pkg[k].get("workspace") is True else pkg.get(k)
    manifests = {
        (d := _loads_toml((p / "Cargo.toml").read_text(encoding="utf-8")))["package"]["name"]: d
        for m in ws.get("members", [])
        for p in (sorted(root.glob(m)) if "*" in m else [root / m])
    }
    all_names = set(manifests)
    pub = {n: m for n, m in manifests.items() if m["package"].get("publish", True) not in (False, [])}
    if not pub:
        errors.append("No publishable workspace crates found")

    for dk, spec in sorted(ws_deps.items()):
        if isinstance(spec, dict) and "path" in spec:
            target = spec.get("package", dk)
            if target in pub and spec.get("version") != ws_ver:
                errors.append(f"[workspace.dependencies].{dk}: version {spec.get('version')!r} != {ws_ver!r}")

    for name in sorted(pub):
        pkg = pub[name]["package"]
        errors += [f"{name}: missing package.{f}" for f in ("version", "edition", "license", "repository", "description") if not (isinstance(v := resolve(pkg, f), str) and v.strip())]
        readme = resolve(pkg, "readme")
        if readme is not True and not (isinstance(readme, str) and readme.strip()):
            errors.append(f"{name}: missing package.readme")
        kws = resolve(pkg, "keywords")
        if not (isinstance(kws, list) and 1 <= len(kws) <= 5 and all(isinstance(k, str) and _KW_RE.match(k) for k in kws)):
            errors.append(f"{name}: keywords must have 1..=5 entries matching ^[A-Za-z][A-Za-z0-9_-]{{0,19}}$")
        cats = resolve(pkg, "categories")
        if not (isinstance(cats, list) and 1 <= len(cats) <= 5 and all(isinstance(c, str) and c.strip() for c in cats)):
            errors.append(f"{name}: categories must have 1..=5 non-empty entries")
        if isinstance(ws_ver, str) and resolve(pkg, "version") != ws_ver:
            errors.append(f"{name}: version mismatch with workspace ({ws_ver})")

    lock_names = [p["name"] for p in lock_pkgs]
    if lock_names != sorted(lock_names):
        errors.append("Cargo.lock [[package]] blocks are not sorted alphabetically by name")
    lock_ws = {p["name"]: p.get("version") for p in lock_pkgs if "source" not in p}
    if set(lock_ws) != all_names:
        errors.append(f"Cargo.lock workspace package set mismatch: extra={sorted(set(lock_ws) - all_names)}, missing={sorted(all_names - set(lock_ws))}")
    errors += [f"Cargo.lock mismatch for {n!r}: {lock_ws.get(n)!r} != {ws_ver!r}" for n in sorted(all_names) if lock_ws.get(n) != ws_ver]

    pub_names, deps_map, dependents, in_deg = set(pub), {}, {n: [] for n in pub}, {}
    for name in sorted(pub_names):
        raw_deps: set[str] = set()
        for dk, s in pub[name].get("dependencies", {}).items():
            is_ws = isinstance(s, dict) and s.get("workspace") is True
            dep_name = s["package"] if isinstance(s, dict) and "package" in s else (ws_deps[dk].get("package", dk) if is_ws and isinstance(ws_deps.get(dk), dict) else dk)
            if dep_name in all_names - {name}:
                raw_deps.add(dep_name)
                ver_pin = ws_deps.get(dk, {}).get("version") if is_ws and isinstance(ws_deps.get(dk), dict) else (s.get("version") if isinstance(s, dict) else s)
                if dep_name in pub_names and ver_pin != ws_ver:
                    errors.append(f"{name}: dependency {dk!r} version pin {ver_pin!r} != {ws_ver!r}")
        if raw_deps - pub_names:
            errors.append(f"{name}: depends on non-publishable crate(s): {sorted(raw_deps - pub_names)}")
        deps = raw_deps & pub_names
        deps_map[name], in_deg[name] = deps, len(deps)
        for dep in deps:
            dependents[dep].append(name)

    heap, order = sorted(n for n, d in in_deg.items() if d == 0), []
    while heap:
        order.append(cur := heapq.heappop(heap))
        for nxt in dependents[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                heapq.heappush(heap, nxt)
    if len(order) != len(pub_names):
        errors.append(f"Dependency cycle among crates: {sorted(pub_names - set(order))}")
    if errors:
        sys.exit("\n".join(f"ERROR: {e}" for e in errors))
    return [{"name": n, "version": str(resolve(pub[n]["package"], "version")), "internal_deps": sorted(deps_map[n])} for n in order]


def verify_packages(root: Path, crates: list[dict]) -> None:
    raw_target = os.environ.get("CARGO_TARGET_DIR")
    target_dir = (Path(raw_target) if Path(raw_target).is_absolute() else root / raw_target) if raw_target else (root / "target")
    pkg_dir = target_dir / "package"
    for c in crates:
        extra = ["--no-verify", "--exclude-lockfile"] if c["internal_deps"] else []
        cmd = ["cargo", "package", "--locked", *extra, "--allow-dirty", "-p", c["name"]]
        subprocess.run(cmd, cwd=root, check=True)
        archive = pkg_dir / f"{c['name']}-{c['version']}.crate"
        if not archive.is_file():
            raise RuntimeError(f"Expected crate archive not found: {archive}")
        size = archive.stat().st_size
        print(f"  {archive.name}: {size / 1024:.1f} KiB")
        if size >= MAX_CRATE_BYTES:
            raise RuntimeError(f"{archive.name} exceeds 10 MiB limit ({size} bytes)")


def _sparse_index_url(name: str) -> str:
    low = name.lower()
    if len(low) == 1:
        prefix = "1"
    elif len(low) == 2:
        prefix = "2"
    elif len(low) == 3:
        prefix = f"3/{low[0]}"
    else:
        prefix = f"{low[:2]}/{low[2:4]}"
    return f"https://index.crates.io/{prefix}/{low}"


def _is_in_sparse_index(name: str, version: str, ignore_errors: bool = False) -> bool:
    req = url_req.Request(_sparse_index_url(name), headers={"User-Agent": USER_AGENT})
    try:
        with url_req.urlopen(req, timeout=15) as resp:
            if resp.status != 200:
                return False
            for line in resp.read().decode("utf-8").splitlines():
                if line.strip() and json.loads(line).get("vers") == version:
                    return True
            return False
    except url_err.URLError as exc:
        if ignore_errors or (isinstance(exc, url_err.HTTPError) and exc.code == 404):
            return False
        raise


def publish_crates(root: Path, crates: list[dict]) -> None:
    if not os.environ.get("CARGO_REGISTRY_TOKEN"):
        sys.exit("ERROR: CARGO_REGISTRY_TOKEN environment variable is required")
    for idx, c in enumerate(crates, 1):
        name, version = c["name"], c["version"]
        if _is_in_sparse_index(name, version):
            print(f"[{idx}/{len(crates)}] {name} {version}: SKIP (already in crates.io index)")
            continue
        for attempt in range(1, 13):
            print(f"[{idx}/{len(crates)}] {name} {version}: publishing (attempt {attempt})...", flush=True)
            proc = subprocess.run(["cargo", "publish", "--locked", "-p", name], cwd=root, text=True, capture_output=True)
            if proc.stdout:
                print(proc.stdout, end="")
            if proc.stderr:
                print(proc.stderr, end="", file=sys.stderr)
            if proc.returncode == 0:
                break
            combined = f"{proc.stdout}\n{proc.stderr}".lower()
            if "429" in combined or "too many" in combined or "rate limit" in combined:
                print(f"  Rate-limited by crates.io (new-crate burst limit); sleeping 610s before retry...", flush=True)
                time.sleep(610)
                continue
            raise subprocess.CalledProcessError(proc.returncode, proc.args, proc.stdout, proc.stderr)
        else:
            raise RuntimeError(f"Exhausted retries publishing {name} {version}")
        deadline = time.monotonic() + 180
        while not _is_in_sparse_index(name, version, ignore_errors=True):
            if (rem := deadline - time.monotonic()) <= 0:
                raise RuntimeError(f"Timed out waiting for {name} {version} in crates.io sparse index (180s)")
            time.sleep(min(5, rem))
        print(f"[{idx}/{len(crates)}] {name} {version}: visible in crates.io sparse index", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate, package, and publish Fire crates.")
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("--check-order", "--verify-package", "--publish"):
        mode.add_argument(flag, action="store_true")
    args = parser.parse_args()
    crates = validate_and_order(ROOT)
    for idx, c in enumerate(crates, 1):
        print(f"{idx:2d}. {c['name']} {c['version']}")
    if args.verify_package:
        verify_packages(ROOT, crates)
    elif args.publish:
        publish_crates(ROOT, crates)


if __name__ == "__main__":
    main()
