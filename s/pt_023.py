#!/usr/bin/env python3
import argparse
import ast
import json
import os
import sys

LOG_TAG = "[PT-DTENSOR-AUDIT]"
OUTPUT_FIELD = "unbacked_symint_sites"
PATTERNS = {"item", "tolist", "nonzero"}


def scan_source(text):
    findings = []
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return [{"kind": "syntax_error", "line": e.lineno, "detail": str(e)}]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = None
            if isinstance(func, ast.Attribute):
                name = func.attr
            elif isinstance(func, ast.Name):
                name = func.id
            if name in PATTERNS:
                findings.append({
                    "kind": name,
                    "line": getattr(node, "lineno", None),
                    "col": getattr(node, "col_offset", None),
                    "hint": "move data-dependent scalar/shape extraction outside torch.compile region"
                })
    return sorted(findings, key=lambda x: (x.get("line") or 0, x.get("col") or 0, x["kind"]))


def torch_env():
    info = {"torch_available": False}
    try:
        import torch  # noqa: F401
        info["torch_available"] = True
        info["torch_version"] = getattr(torch, "__version__", "unknown")
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["cuda_device_count"] = torch.cuda.device_count()
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception as e:
        info["torch_error"] = str(e)
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description="Audit Python source for likely unbacked SymInt trigger sites around torch.compile + DTensor.")
    p.add_argument("path", nargs="?", default=None, help="Python file to inspect")
    p.add_argument("--stdin", action="store_true", help="Read Python source from stdin")
    args = p.parse_args(argv)

    source = ""
    target = None
    if args.stdin:
        source = sys.stdin.read()
        target = "<stdin>"
    elif args.path:
        target = os.path.abspath(args.path)
        with open(target, "r", encoding="utf-8") as f:
            source = f.read()

    report = {
        "tool": os.path.basename(__file__),
        "log_tag": LOG_TAG,
        "target": target,
        OUTPUT_FIELD: scan_source(source) if source else [],
        "summary": "Potential data-dependent scalar/shape extraction sites found" if source else "No input provided; pass a file path or --stdin",
        "environment": torch_env(),
        "safe_note": "Read-only diagnostic; no environment mutation performed."
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
