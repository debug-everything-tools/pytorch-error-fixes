#!/usr/bin/env python3
import argparse
import json
import os
import platform
import re
import sys


def collect_text(path):
    if not path:
        return ""
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    return path


def audit(text):
    lower = text.lower()
    findings = []
    if "must be specialized because the guards generated for it are too complex" in lower:
        findings.append({
            "kind": "complex_guard_signature",
            "severity": "high",
            "evidence": "Found exact export specialization error signature"
        })
    if re.search(r"dynamic_shapes\s*=", text):
        findings.append({
            "kind": "dynamic_shapes_present",
            "severity": "info",
            "evidence": "Callsite appears to pass dynamic_shapes"
        })
    if re.search(r"\bDim\s*\(\s*['\"][^'\"]+['\"]", text):
        findings.append({
            "kind": "named_dim_detected",
            "severity": "medium",
            "evidence": "Named torch.export.Dim(...) detected; named constraints can over-specialize"
        })
    if re.search(r"\b(min|max)\s*=\s*\d+", text):
        findings.append({
            "kind": "bounded_dim_detected",
            "severity": "medium",
            "evidence": "Explicit min/max bounds detected; verify they match real traffic"
        })
    if re.search(r"if\s+.*\.shape|if\s+.*size\(|if\s+.*numel\(", text):
        findings.append({
            "kind": "python_shape_control_flow",
            "severity": "high",
            "evidence": "Python control flow appears to depend on tensor shape/value"
        })
    if re.search(r"//|%|/", text) and re.search(r"shape|size\(", text):
        findings.append({
            "kind": "shape_arithmetic_present",
            "severity": "medium",
            "evidence": "Shape arithmetic or slicing logic may create complex guards"
        })
    return findings


def main():
    p = argparse.ArgumentParser(description="Audit torch.export dynamic-shape guard failures without changing the environment.")
    p.add_argument("input", nargs="?", help="Path to a text/code file, or a raw error/code snippet")
    args = p.parse_args()

    text = collect_text(args.input)
    try:
        import torch  # type: ignore
        torch_info = {
            "available": True,
            "version": getattr(torch, "__version__", "unknown"),
            "cuda": getattr(torch.version, "cuda", None),
        }
    except Exception as e:
        torch_info = {"available": False, "error": repr(e)}

    report = {
        "tool": "pt019_export_dim_audit",
        "script_name": "pt019_export_dim_audit.py",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch_info,
        "input_provided": bool(args.input),
        "dynamic_dim_conflicts": audit(text),
        "recommended_method": "Dim-Spec-MinimalGuard",
        "safe_next_steps": [
            "Prefer tensorized control flow such as torch.where or boolean masks over Python branching on tensor-derived values.",
            "Keep only necessary dynamic dimensions; avoid unnecessary named Dim coupling and overly tight min/max bounds.",
            "If export is not mandatory, test torch.compile(dynamic=True) for runtime polymorphism."
        ]
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
