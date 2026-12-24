"""Read-only capability check. No package installation, network or implicit device initialization."""

import argparse
import hashlib
import importlib
import inspect
import json
import os
import sys
from importlib import metadata
from pathlib import Path

GROUPS = {
    "core": "jit view alloc scope.vector scope.simd load_gm_to_ub store_ub_to_gm",
    "softmax": "simd.vlds simd.vsts simd.vdup simd.vdupv simd.vmax simd.vreduce simd.vcadd simd.vexp simd.vexpdif simd.vsub simd.vdiv simd.vmul simd.vadd",
    "topk": "sort_pairs subview simd.vci simd.vbitcast simd.vadds simd.vsts simd.vdintlv simd.vld2 simd.vlds",
    "radix": "simd.chistv2 simd.vsqz simd.vscatter simd.vgather simd.vcmp simd.vsel",
    "runs": "vbs32 merge_sort",
    "gemm": "scope.cube load_gm_to_l1 cube.mmad store_l0c_to_gm FixpipeL0C2GMParams FixpipeDMAMode.NZ2ND FixpipePreQuantMode.F322BF16",
    "projection": "pipeline scope.cube.task scope.vector.task sub_block_id copy_l0c_to_ub FixpipeDualDstMode.ROW_SPLIT simd.vmuls simd.vexp simd.vdiv",
    "mx": "MxFormat cube.mmad_mx load_gm_to_l1_mx_scale",
    "l0": "copy_l1_to_l0 cube.mmad_l0",
    "streaming": "LoadGM2UBParams LoadL2CachePolicy.NOTALLOC_CLEAN",
    "atomic": "atomic_cas atomic_xchg atomic_add atomic_max atomic_min",
    "sync": "sync.set_flag sync.wait_flag sync.block_set_flag sync.block_wait_flag sync.mutex_lock sync.mutex_unlock",
}


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def lookup(module, name):
    for key in name.removeprefix("tla.").split("."):
        if not key.isidentifier() or key.startswith("_"):
            raise ValueError(f"expected a public TLA symbol, got {name}")
        module = getattr(module, key)
    return module


def describe(module, name, docs):
    try:
        obj = lookup(module, name)
    except AttributeError:
        return None
    try:
        params = inspect.signature(obj)
        signature = str(
            params.replace(parameters=[p for p in params.parameters.values() if not p.name.startswith("_")])
        )
    except (ValueError, TypeError):
        signature = None
    result = {"signature": signature}
    if docs:
        result["doc"] = inspect.getdoc(obj)
    return result


def report(features=(), symbols=(), device=False, docs=False):
    info = {
        "python": sys.version.split()[0],
        "packages": {p: version(p) for p in ("triton-ascend", "triton", "torch", "torch-npu")},
        "core_limit": os.getenv("NPU_DEVICE_LIMIT"),
    }
    try:
        import triton

        tla = importlib.import_module("triton.language.extra.tla")
        info.update(triton_path=triton.__file__, tla_path=tla.__file__)
        default = Path(triton.__file__).parent / "backends/ascend/bishengir/bin/bishengir-compile"
        compiler = Path(os.environ.get("TRITON_NPU_COMPILER_PATH", str(default)))
        info["compiler_candidate"] = str(compiler)
        info["compiler_overridden"] = "TRITON_NPU_COMPILER_PATH" in os.environ
        if compiler.is_file():
            h = hashlib.sha256()
            with compiler.open("rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            info["compiler_sha256"] = h.hexdigest()
        wanted = {"core", *features}
        if "projection" in wanted:
            wanted.update(("gemm", "softmax"))
        names = sorted(set(symbols).union(*(GROUPS[g].split() for g in wanted)))
        info["symbols"] = {n: describe(tla, n, docs and n in symbols) for n in names}
        info["missing"] = [n for n in names if info["symbols"][n] is None]
        if device:
            import torch
            import torch_npu  # noqa: F401
            from triton.runtime import driver

            index = torch.npu.current_device()
            props = driver.active.utils.get_device_properties(index)
            info["device"] = dict(
                index=index,
                name=torch.npu.get_device_name(index),
                cube=props["num_aicore"],
                vector=props["num_vectorcore"],
            )
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature", action="append", default=[], choices=sorted(GROUPS))
    parser.add_argument("--api", action="append", default=[], help="e.g. simd.vscatter")
    parser.add_argument("--doc", action="store_true", help="include installed docstrings for requested APIs")
    parser.add_argument("--device", action="store_true", help="also query the current NPU")
    a = parser.parse_args()
    info = report(a.feature, a.api, a.device, a.doc)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return int(bool(info.get("error") or info.get("missing")))


if __name__ == "__main__":
    sys.exit(main())
