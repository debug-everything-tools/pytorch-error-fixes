#!/usr/bin/env python3
import argparse, json, os, platform, sys

def main():
    p = argparse.ArgumentParser(
        description="Audit PyTorch meta tensors without modifying the environment."
    )
    p.add_argument("--module", default="", help="Optional module to import and inspect, e.g. pkg.model:build_model")
    p.add_argument("--call", action="store_true", help="Call the imported attribute if it is callable")
    args = p.parse_args()

    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "torch_imported": False,
        "torch_version": None,
        "cuda_available": None,
        "cuda_device_count": None,
        "module_target": args.module or None,
        "model_inspected": False,
        "unmaterialized_meta_params": [],
        "errors": [],
    }

    try:
        import torch
        report["torch_imported"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["cuda_device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception as e:
        report["errors"].append(f"torch import failed: {type(e).__name__}: {e}")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if args.module:
        try:
            import importlib
            mod_name, _, attr_name = args.module.partition(":")
            mod = importlib.import_module(mod_name)
            obj = getattr(mod, attr_name) if attr_name else mod
            if args.call and callable(obj):
                obj = obj()
            if hasattr(obj, "named_parameters"):
                report["model_inspected"] = True
                for name, p in obj.named_parameters(recurse=True):
                    if getattr(p, "is_meta", False):
                        report["unmaterialized_meta_params"].append({
                            "name": name,
                            "shape": list(p.shape),
                            "dtype": str(p.dtype),
                            "device": str(p.device),
                        })
                for name, b in getattr(obj, "named_buffers", lambda **_: [])(recurse=True):
                    if getattr(b, "is_meta", False):
                        report["unmaterialized_meta_params"].append({
                            "name": name,
                            "shape": list(b.shape),
                            "dtype": str(b.dtype),
                            "device": str(b.device),
                            "kind": "buffer",
                        })
            else:
                report["errors"].append("target has no named_parameters(); nothing to inspect")
        except Exception as e:
            report["errors"].append(f"module inspection failed: {type(e).__name__}: {e}")

    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
