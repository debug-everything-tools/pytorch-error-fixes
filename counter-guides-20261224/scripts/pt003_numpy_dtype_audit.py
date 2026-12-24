#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys

OUTPUT_FIELD = "numpy_dynamic_dtype_refs"
LOG_TAG = "[PT-DTYPE-AUDIT]"


def torch_probe():
    info = {"torch_importable": False}
    try:
        import torch  # noqa: F401
        info["torch_importable"] = True
        info["torch_version"] = getattr(torch, "__version__", None)
        cuda = getattr(torch, "cuda", None)
        info["cuda_available"] = bool(cuda and torch.cuda.is_available())
        if info["cuda_available"]:
            info["cuda_device_count"] = torch.cuda.device_count()
            info["cuda_device_0"] = torch.cuda.get_device_name(0)
    except Exception as e:
        info["torch_error"] = repr(e)
    return info


def numpy_dtype_hints():
    hints = []
    try:
        import numpy as np
        candidates = []
        dtypes_mod = getattr(np, "dtypes", None)
        if dtypes_mod is not None:
            for name in ("Float32DType", "Float64DType", "Int64DType", "BoolDType"):
                obj = getattr(dtypes_mod, name, None)
                if obj is not None:
                    candidates.append(f"numpy.dtypes.{name}")
        candidates.append(type(np.dtype(np.float32)).__module__ + "." + type(np.dtype(np.float32)).__name__)
        hints = sorted(set(candidates))
    except Exception:
        hints = []
    return hints


def main():
    ap = argparse.ArgumentParser(
        description="Audit environment hints related to PyTorch weights_only failures on NumPy dtype objects."
    )
    ap.add_argument("checkpoint", nargs="?", help="Optional checkpoint path to stat only; file is not loaded")
    args = ap.parse_args()

    report = {
        "script": os.path.basename(__file__),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "checkpoint": None,
        OUTPUT_FIELD: {
            "present": False,
            "reason": "No checkpoint content is executed or deserialized by this audit script.",
            "static_limit": "Dynamic NumPy dtype objects may be constructed only during unpickling, so absence here does not prove safety.",
            "recommended_next_step": "Re-save in a controlled environment as a pure state_dict checkpoint containing only Tensor/Parameter/OrderedDict values.",
            "known_numpy_dtype_class_hints": numpy_dtype_hints()
        },
        "torch_env": torch_probe()
    }

    if args.checkpoint:
        p = os.path.abspath(args.checkpoint)
        entry = {"path": p, "exists": os.path.exists(p)}
        if entry["exists"]:
            st = os.stat(p)
            entry["size_bytes"] = st.st_size
        else:
            entry["error"] = "path_not_found"
        report["checkpoint"] = entry

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
