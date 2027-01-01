#!/usr/bin/env python3
import argparse
import json
import os
import sys


def build_report(path):
    report = {
        "script": "pt045_ddp_prefix_audit.py",
        "path": path,
        "exists": os.path.exists(path),
        "torch_available": False,
        "load_ok": False,
        "error": None,
        "top_level_type": None,
        "state_dict_source": None,
        "total_keys": 0,
        "module_prefix_keys": 0,
        "module_prefix_key_ratio": 0.0,
        "sample_prefixed_keys": [],
        "sample_non_prefixed_keys": [],
        "top_level_keys": []
    }
    if not report["exists"]:
        report["error"] = "path does not exist"
        return report
    try:
        import torch  # type: ignore
        report["torch_available"] = True
    except Exception as e:
        report["error"] = "torch import failed: %s" % e
        return report
    try:
        obj = torch.load(path, map_location="cpu")
        report["load_ok"] = True
        report["top_level_type"] = type(obj).__name__
        if isinstance(obj, dict):
            report["top_level_keys"] = [str(k) for k in list(obj.keys())[:12]]
        state_dict = None
        if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
            state_dict = obj["state_dict"]
            report["state_dict_source"] = "checkpoint['state_dict']"
        elif isinstance(obj, dict) and all(isinstance(k, str) for k in obj.keys()):
            state_dict = obj
            report["state_dict_source"] = "checkpoint"
        else:
            report["error"] = "no dict-like state_dict found"
            return report
        keys = [k for k in state_dict.keys() if isinstance(k, str)]
        total = len(keys)
        prefixed = [k for k in keys if k.startswith("module.")]
        non_prefixed = [k for k in keys if not k.startswith("module.")]
        report["total_keys"] = total
        report["module_prefix_keys"] = len(prefixed)
        report["module_prefix_key_ratio"] = round((len(prefixed) / total), 6) if total else 0.0
        report["sample_prefixed_keys"] = prefixed[:5]
        report["sample_non_prefixed_keys"] = non_prefixed[:5]
    except Exception as e:
        report["error"] = "%s: %s" % (type(e).__name__, e)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Audit a PyTorch checkpoint for top-level 'module.' key prefix usage."
    )
    parser.add_argument("checkpoint", nargs="?", default=None, help="Path to a .pt/.pth checkpoint file")
    args = parser.parse_args(argv)
    if not args.checkpoint:
        print(json.dumps({"script": "pt045_ddp_prefix_audit.py", "path": None, "module_prefix_key_ratio": 0.0, "note": "Pass a checkpoint path to audit module. key prefixes."}, indent=2, ensure_ascii=False))
        return 0
    print(json.dumps(build_report(args.checkpoint), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
