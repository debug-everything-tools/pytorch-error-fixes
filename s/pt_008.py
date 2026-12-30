#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def _safe_torch_info():
    info = {"available": False}
    try:
        import torch  # type: ignore
        info.update(
            {
                "available": True,
                "version": getattr(torch, "__version__", None),
                "cuda_available": bool(torch.cuda.is_available()) if hasattr(torch, "cuda") else False,
                "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
                "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            }
        )
        if info["device_count"]:
            info["devices"] = [torch.cuda.get_device_name(i) for i in range(info["device_count"])]
        try:
            from torch.utils import _pytree as pytree  # type: ignore
            info["pytree_module"] = getattr(pytree, "__name__", "torch.utils._pytree")
            info["has_register_pytree_node"] = hasattr(pytree, "register_pytree_node")
        except Exception as e:
            info["pytree_error"] = repr(e)
    except Exception as e:
        info["error"] = repr(e)
    return info


def build_report(sample_keys):
    env_logs = os.environ.get("TORCH_LOGS")
    custom_mapping_args = {
        "error_signature": "torch._dynamo.exc.Unsupported: call_function args: UserDefinedObjectVariable(EasyDict)",
        "preferred_method": "Compile-Boundary-Unpack",
        "first_choice": "Keep non-tensor config outside compiled graph with torch.compile(fullgraph=False); if config must cross compile/export boundary, use dataclass/NamedTuple or register a PyTree node.",
        "sample_keys": sample_keys,
        "signals": {
            "torch_logs_contains_dynamo": bool(env_logs and "dynamo" in env_logs.lower()),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
    return {
        "script": "pt008_dynamo_container_audit.py",
        "safe_readonly": True,
        "custom_mapping_args": custom_mapping_args,
        "torch": _safe_torch_info(),
        "tips": [
            "This script is read-only and does not modify environment, files, or packages.",
            "If your config object is a custom mapping, avoid assuming dict conversion alone guarantees torch.compile/export compatibility.",
            "Use minimal eager repro first, then verify compile boundary or PyTree registration path.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description="Read-only audit for torch.compile custom container issues such as EasyDict.")
    p.add_argument("--sample-keys", default="lr,beta1,beta2", help="Comma-separated example config keys for report context")
    args = p.parse_args()
    sample_keys = [k.strip() for k in args.sample_keys.split(",") if k.strip()]
    print(json.dumps(build_report(sample_keys), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
