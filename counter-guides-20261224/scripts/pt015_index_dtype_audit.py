#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def collect_report(path_hint=None):
    report = {
        "script": "pt015_index_dtype_audit.py",
        "error_signature": "torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised: LoweringException: AssertionError: indices must be int64, byte or bool. Got [torch.float32]",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "env_flags": {
            "TORCH_COMPILE_DEBUG": os.environ.get("TORCH_COMPILE_DEBUG"),
            "TORCHDYNAMO_REPRO_AFTER": os.environ.get("TORCHDYNAMO_REPRO_AFTER"),
        },
        "non_int_index_sites": [],
    }
    try:
        import torch  # noqa: F401
        report["torch"] = {
            "version": getattr(torch, "__version__", None),
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()),
        }
        if torch.cuda.is_available():
            report["torch"]["current_device"] = int(torch.cuda.current_device())
            report["torch"]["device_name"] = torch.cuda.get_device_name(torch.cuda.current_device())
        samples = [
            ("float32_index", torch.tensor([0.0, 2.0], dtype=torch.float32)),
            ("int64_index", torch.tensor([0, 2], dtype=torch.int64)),
            ("bool_mask", torch.tensor([True, False, True], dtype=torch.bool)),
        ]
        for name, idx in samples:
            report["non_int_index_sites"].append({
                "site": name,
                "dtype": str(idx.dtype),
                "allowed_for_index": idx.dtype in (torch.int64, torch.bool, torch.uint8),
                "rank": int(idx.dim()),
                "numel": int(idx.numel()),
            })
    except Exception as exc:
        report["torch"] = {"import_error": f"{type(exc).__name__}: {exc}"}
    if path_hint:
        report["path_hint"] = path_hint
        if os.path.exists(path_hint):
            report["path_exists"] = True
            hits = []
            try:
                with open(path_hint, "r", encoding="utf-8", errors="replace") as f:
                    for lineno, line in enumerate(f, 1):
                        s = line.strip()
                        if any(tok in s for tok in ("gather(", "index_select(", "[", "aten.index.Tensor")):
                            hits.append({"line": lineno, "code": s[:200]})
                        if len(hits) >= 12:
                            break
            except Exception as exc:
                hits.append({"read_error": f"{type(exc).__name__}: {exc}"})
            report["non_int_index_sites"].extend(hits)
        else:
            report["path_exists"] = False
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Read-only PyTorch index dtype audit for pt_015 Inductor lowering failures."
    )
    parser.add_argument("path", nargs="?", help="Optional source file to scan for indexing call sites")
    args = parser.parse_args()
    print(json.dumps(collect_report(args.path), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
