#!/usr/bin/env python3
import argparse
import json
import os
import sys
from datetime import datetime


def _type_name(v):
    t = type(v)
    return getattr(t, "__module__", "") + "." + getattr(t, "__name__", str(t))


def _is_primitive(v):
    return v is None or isinstance(v, (bool, int, float, str))


def audit_checkpoint(path):
    report = {
        "ok": False,
        "path": os.path.abspath(path),
        "exists": os.path.exists(path),
        "torch_available": False,
        "load_mode": None,
        "top_level_type": None,
        "non_tensor_meta_keys": [],
        "notes": [],
    }
    if not report["exists"]:
        report["notes"].append("file_not_found")
        return report
    try:
        import torch  # noqa: F401
        report["torch_available"] = True
    except Exception as e:
        report["notes"].append("torch_import_failed: %s" % e)
        return report
    try:
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=False)
        report["load_mode"] = "weights_only_false_for_audit"
        report["top_level_type"] = _type_name(obj)
        if isinstance(obj, dict):
            for k, v in obj.items():
                is_tensor = hasattr(torch, "is_tensor") and torch.is_tensor(v)
                is_state_dict = isinstance(v, dict) and all(
                    isinstance(sk, str) and hasattr(torch, "is_tensor") and torch.is_tensor(sv)
                    for sk, sv in v.items()
                )
                if not is_tensor and not is_state_dict and not _is_primitive(v):
                    report["non_tensor_meta_keys"].append({
                        "key": str(k),
                        "type": _type_name(v),
                        "repr": repr(v)[:160],
                    })
        else:
            report["notes"].append("top_level_object_is_not_dict")
        report["ok"] = True
    except Exception as e:
        report["notes"].append("load_failed: %s" % e)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Audit a PyTorch checkpoint for non-tensor metadata that may break weights_only=True loading."
    )
    p.add_argument("checkpoint", nargs="?", default=None, help="Path to a .pt/.pth checkpoint file")
    args = p.parse_args(argv)
    if not args.checkpoint:
        print(json.dumps({"ok": True, "path": None, "non_tensor_meta_keys": [], "notes": ["No checkpoint path provided; pass a .pt/.pth path to audit."]}, indent=2, ensure_ascii=False))
        return 0
    report = audit_checkpoint(args.checkpoint)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
