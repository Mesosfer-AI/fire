"""Run the packaged Fire benchmark on an existing Colab T4, or resume a download."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
API = "https://colaboratory.googleapis.com"
http = requests.Session()
http.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=1, allowed_methods={"GET", "PUT"},
    status_forcelist=(429, 502, 503, 504))))

# Executed in a dedicated process on Colab. The notebook supplies all settings,
# setup and benchmark commands. Replace the interactive download with a ZIP.
RUNNER = """
import hashlib, json, shutil, sys, traceback
from pathlib import Path
base = Path(sys.argv[1])
try:
    data = base.with_suffix('.ipynb').read_bytes()
    if hashlib.sha256(data).hexdigest() != sys.argv[2]:
        raise ValueError('Notebook checksum mismatch')
    cells = json.loads(data)['cells']
    env = {'__name__': '__main__'}
    for cell in cells[1:3]:
        exec(''.join(cell['source']), env)
    # Publish the output path so the client can checkpoint raw.json during training.
    env['output'] = env['root'] / base.name
    base.with_suffix('.progress').write_text(str(env['output'].relative_to('/content')))
    benchmark = ''.join(cells[3]['source'])
    import ast
    tree = ast.parse(benchmark)
    assignment = tree.body[0]
    if not isinstance(assignment, ast.Assign) or assignment.targets[0].id != 'output':
        raise ValueError('Unexpected benchmark cell')
    tree.body.pop(0)
    exec(compile(tree, 'benchmark', 'exec'), env)
    shutil.make_archive(str(base), 'zip', env['output'])
    state = {'exit': env['result'].returncode}
except Exception as exc:
    traceback.print_exc()
    state = {'error': str(exc)}
base.with_suffix('.tmp').write_text(json.dumps(state))
base.with_suffix('.tmp').replace(base.with_suffix('.json'))
"""


def google_headers():
    cli = shutil.which("gcloud") or str(Path(os.environ["LOCALAPPDATA"]) /
                                       "Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd")
    token = subprocess.check_output([cli, "auth", "application-default", "print-access-token"],
                                    text=True).strip()
    project = os.getenv("GOOGLE_CLOUD_PROJECT") or subprocess.check_output(
        [cli, "config", "get-value", "project"], text=True).strip()
    if not project or project == "(unset)":
        raise RuntimeError("Set GOOGLE_CLOUD_PROJECT or configure a gcloud project")
    return {"Authorization": "Bearer " + token, "X-Goog-User-Project": project}


def runtime():
    response = http.get(API + "/v1beta/runtimes", headers=google_headers(), timeout=30)
    response.raise_for_status()
    runtimes = response.json().get("runtimes", [])
    matches = [r for r in runtimes
               if r["runtimeSpec"].get("accelerator") == "T4"]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one connected T4, found {len(matches)}")
    rt = matches[0]
    rt["direct"] = sum(r["name"] == rt["name"] for r in runtimes) > 1
    return rt


def transfer(rt, path, data=None):
    info = rt["connectionInfo"]
    headers = {"X-Colab-Runtime-Proxy-Token": info["token"]}
    url = info["url"].rstrip("/")
    if data is None:
        response = http.get(url + "/files/content/" + path, headers=headers, timeout=30)
    else:
        body = {"type": "file", "format": "base64", "content": base64.b64encode(data).decode()}
        response = http.put(url + "/api/contents/content/" + path, json=body,
                                headers=headers, timeout=90)
    if response.status_code == 404 and data is None:
        return None
    if not response.ok:
        raise RuntimeError(f"Colab file transfer failed, HTTP {response.status_code}")
    return response.content


def mcp(tool, args):
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": tool, "arguments": args}}
    headers = dict(google_headers(), Accept="application/json, text/event-stream")
    response = requests.post(API + "/mcp", headers=headers, json=request, timeout=90)
    response.raise_for_status()
    if "text/event-stream" in response.headers.get("Content-Type", ""):
        events = (json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:"))
        reply = next(event for event in events if event.get("id") == request["id"])
    else:
        reply = response.json()
    result = reply.get("result", {})
    if not result or result.get("isError"):
        raise RuntimeError(f"Colab rejected {tool}: {reply.get('error', {}).get('message', 'tool error')}")
    return result


def launch_direct(rt, code):
    """Address a specific runtime proxy when MCP returns duplicate runtime names."""
    from websockets.sync.client import connect
    info = rt["connectionInfo"]
    headers = {"X-Colab-Runtime-Proxy-Token": info["token"]}
    url = info["url"].rstrip("/") + "/api/kernels"
    res = http.post(url, headers=headers, json={"name": "python3"}, timeout=45)
    if not res.ok:
        raise RuntimeError(f"Kernel creation failed, HTTP {res.status_code}")
    kernel = url + "/" + res.json()["id"]
    try:
        msg = dict(msg_id=uuid.uuid4().hex, username="fire", session=uuid.uuid4().hex,
                   msg_type="execute_request", version="5.3")
        content = dict(code=code, silent=False, store_history=False, allow_stdin=False,
                       user_expressions={}, stop_on_error=True)
        time.sleep(3)
        with connect(kernel.replace("https://", "wss://", 1) + "/channels?session_id=" + msg["session"],
                     additional_headers=headers, open_timeout=30, compression=None, ping_interval=None) as ws:
            ws.send(json.dumps(dict(header=msg, parent_header={}, metadata={}, channel="shell",
                                    content=content, buffers=[])))
            for _ in range(100):
                reply = json.loads(ws.recv(timeout=60))
                if reply.get("parent_header", {}).get("msg_id") != msg["msg_id"]:
                    continue
                if reply["header"]["msg_type"] == "execute_reply":
                    if reply["content"]["status"] != "ok":
                        raise RuntimeError(reply["content"].get("evalue", "Launch failed"))
                    return
            raise RuntimeError("Missing launch acknowledgement")
    finally:
        http.delete(kernel, headers=headers, timeout=30)


def launch(rt, name, data):
    transfer(rt, name + ".ipynb", data)
    base = "/content/" + name
    digest = hashlib.sha256(data).hexdigest()
    code = f"""import subprocess, sys
assert 'T4' in subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
with open('{base}.log', 'x') as log:
    job = subprocess.Popen([sys.executable, '-u', '-c', {RUNNER!r}, '{base}', '{digest}'],
                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(job.pid)"""
    if rt.get("direct"):
        return launch_direct(rt, code)
    args = {"session": rt["name"] + "/sessions/" + str(uuid.uuid4()),
            "executionId": str(uuid.uuid4()), "code": code}
    result = mcp("execute_code", args)
    value = result.get("structuredContent") or json.loads(result["content"][0]["text"])
    if value.get("executionError"):
        raise RuntimeError(value["executionError"]["value"])
    return args["session"]


def collect(rt, name, interval):
    folder = HERE / "results"
    folder.mkdir(exist_ok=True)
    deadline = time.monotonic() + 3600
    refresh = time.monotonic() + 1200
    remote = None
    partial = folder / (name + ".partial.json")
    while time.monotonic() < deadline:
        if time.monotonic() >= refresh:
            updated = runtime()
            if (updated["name"] != rt["name"] or
                    updated["connectionInfo"]["url"] != rt["connectionInfo"]["url"]):
                raise RuntimeError("Connected T4 changed")
            rt = updated
            refresh = time.monotonic() + 1200
        try:
            marker = transfer(rt, name + ".json")
            if marker is None:
                if remote is None:
                    remote = transfer(rt, name + ".progress")
                if remote:
                    path = remote.decode().split("/")
                    if len(path) != 2 or not path[0].startswith("fire-") or path[1] != name:
                        raise ValueError("Unexpected result path")
                    snapshot = transfer(rt, remote.decode() + "/raw.json")
                    if snapshot and json.loads(snapshot).get("runs"):
                        partial.with_suffix(".tmp").write_bytes(snapshot)
                        partial.with_suffix(".tmp").replace(partial)
        except (requests.Timeout, requests.ConnectionError):
            marker = None
        if marker is not None:
            break
        time.sleep(interval)
    else:
        raise TimeoutError(f"Resume with --resume {name}")
    state = json.loads(marker)
    if "error" in state:
        raise RuntimeError(state["error"])
    data = transfer(rt, name + ".zip")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if archive.testzip():
            raise RuntimeError("Corrupt ZIP")
        report = json.loads(archive.read("raw.json"))
    destination = folder / (name + ".zip")
    destination.with_suffix(".part").write_bytes(data)
    destination.with_suffix(".part").replace(destination)
    partial.unlink(missing_ok=True)
    print(destination)
    for key, row in report["runs"].items():
        if key.startswith("train/d12/float16/"):
            print(key, row.get("step_median_ms"), "ms", row.get("tok_per_s"), "tok/s")
    for order, check in report["checks"].items():
        if "_then_" in order:
            print(order, check)
    if state["exit"] or report["issues"] or not report["environment"].get("complete"):
        raise RuntimeError(f"Review results: {report['issues']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", help="Existing job name, e.g. results-1234abcd")
    parser.add_argument("--snapshot", action="store_true", help="Run the existing notebook without repackaging")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between status checks")
    options = parser.parse_args()
    name = options.resume or "results-" + uuid.uuid4().hex[:8]
    if not name.startswith("results-") or len(name) != 16 or not all(
            c in "0123456789abcdef" for c in name[8:]) or options.interval < 1:
        parser.error("Expected results-XXXXXXXX and a positive interval")
    rt = runtime()
    print(name, flush=True)
    if options.resume:
        collect(rt, name, options.interval)
    else:
        if not options.snapshot:
            subprocess.run([sys.executable, str(HERE / "package_colab.py")], check=True)
        session = launch(rt, name, (HERE / "Fire_vs_PyTorch.ipynb").read_bytes())
        try:
            collect(rt, name, options.interval)
        finally:
            if session and transfer(rt, name + ".json") is not None:
                try:
                    mcp("delete_session", {"name": session})
                except (RuntimeError, requests.RequestException):
                    print("Colab did not confirm benchmark session cleanup.", file=sys.stderr)
