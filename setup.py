"""Build the host Rust cdylib into the Python wheel without touching python/fire."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class NativeBuild(build_py):
    def run(self):
        super().run()
        name = {"win32": "fire_ffi.dll", "darwin": "libfire_ffi.dylib"}.get(
            sys.platform, "libfire_ffi.so")
        command = ["cargo", "build", "--locked", "--release", "-p", "fire-ffi",
                   "--message-format=json-render-diagnostics"]
        result = subprocess.run(command, stdout=subprocess.PIPE, check=True)
        messages = map(json.loads, result.stdout.splitlines())
        libraries = [Path(f) for m in messages if m.get("reason") == "compiler-artifact"
                     and m["target"]["name"] == "fire_ffi"
                     for f in m["filenames"] if Path(f).name == name]
        if len(libraries) != 1:
            raise RuntimeError(f"Expected exactly one host {name}, got {libraries}")
        shutil.copy2(libraries[0], Path(self.build_lib) / "fire" / name)


class NativeWheel(bdist_wheel):
    def get_tag(self):
        # ctypes calls the C ABI. The library has no CPython ABI dependency.
        return "py3", "none", super().get_tag()[2]


setup(distclass=NativeDistribution, cmdclass={"build_py": NativeBuild, "bdist_wheel": NativeWheel})
