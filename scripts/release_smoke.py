"""Run with python -I in a fresh virtual environment after installing the wheel."""
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import tempfile


def main():
    if not sys.flags.isolated or sys.prefix == sys.base_prefix or os.getenv("FIRE_FFI_LIB"):
        raise RuntimeError("Use a clean venv with python -I and FIRE_FFI_LIB unset")
    import fire
    from fire import _ffi

    dist = metadata.distribution("fire-ai")
    native = Path(_ffi.get_lib()._name).resolve()
    expected = Path(fire.__file__).resolve().parent / _ffi._default_lib_name()
    if (native != expected or Path(sys.prefix).resolve() not in native.parents
            or not any(dist.locate_file(f).resolve() == native for f in dist.files)):
        raise RuntimeError(f"FFI did not come from wheel RECORD: {native}")
    if fire.__version__ != dist.version:
        raise RuntimeError("Version mismatch")
    x = fire.tensor([1., 2., 3.], requires_grad=True)
    loss = (x * x).sum()
    loss.backward()
    if loss.item() != 14 or x.grad.tolist() != [2., 4., 6.]:
        raise RuntimeError("Autograd regression")
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "smoke.safetensors"
        fire.save({"x": x.detach()}, checkpoint)
        if fire.load(checkpoint)["x"].tolist() != x.tolist():
            raise RuntimeError("Serialization regression")
    print(json.dumps(dict(python=sys.version.split()[0], version=dist.version,
                          native=native.name, loss=loss.item(), grad=x.grad.tolist())))


if __name__ == "__main__":
    main()
