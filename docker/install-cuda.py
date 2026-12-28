"""Installs only the CUDA compiler and static runtime from NVIDIA's archives.

usage: install-cuda.py <full version>...    e.g. 12.9.1 -> /usr/local/cuda-12.9

For systems NVIDIA has no packages for. Checksums come from NVIDIA's manifest.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
# CUDA 13 split the compiler into more components than CUDA 12.
COMPONENTS = ("cuda_nvcc", "cuda_crt", "libnvvm", "cuda_cudart", "cuda_cccl", "cccl")

for version in sys.argv[1:]:
    prefix = "/usr/local/cuda-" + ".".join(version.split(".")[:2])
    os.makedirs(prefix, exist_ok=True)
    with urllib.request.urlopen(f"{BASE}redistrib_{version}.json") as r:
        manifest = json.load(r)
    for name in COMPONENTS:
        archive = manifest.get(name, {}).get("linux-x86_64")
        if not archive:
            continue
        with urllib.request.urlopen(BASE + archive["relative_path"]) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != archive["sha256"]:
            sys.exit(f"{archive['relative_path']}: checksum mismatch")
        with tempfile.NamedTemporaryFile(suffix=".tar.xz") as f:
            f.write(data)
            f.flush()
            subprocess.run(["tar", "-xf", f.name, "--strip-components=1", "-C", prefix], check=True)
        print(f"{prefix}: {name} {manifest[name]['version']}", flush=True)
    # nvcc looks for the static runtime in lib64; the archives have it in lib.
    if not os.path.exists(prefix + "/lib64"):
        os.symlink("lib", prefix + "/lib64")
