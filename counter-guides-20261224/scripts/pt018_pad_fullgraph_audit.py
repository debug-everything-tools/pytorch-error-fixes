#!/usr/bin/env python3
import argparse
import json
import platform
import sys


def detect_torch():
    info = {
        "installed": False,
        "version": None,
        "cuda": None,
        "compile_available": False,
        "pad_sequence_padding_side_kw": False,
    }
    try:
        import inspect
        import torch
        from torch.nn.utils.rnn import pad_sequence

        info["installed"] = True
        info["version"] = getattr(torch, "__version__", None)
        info["cuda"] = getattr(torch.version, "cuda", None)
        info["compile_available"] = hasattr(torch, "compile")
        try:
            sig = inspect.signature(pad_sequence)
            info["pad_sequence_padding_side_kw"] = "padding_side" in sig.parameters
        except Exception:
            info["pad_sequence_padding_side_kw"] = False
    except Exception as e:
        info["import_error"] = f"{type(e).__name__}: {e}"
    return info


def classify(torch_info):
    if not torch_info["installed"]:
        return {
            "status": "torch_not_installed",
            "summary": "PyTorch is not importable in this interpreter.",
            "recommended_path": "Install or activate the intended PyTorch environment, then re-run this audit.",
        }
    if not torch_info["compile_available"]:
        return {
            "status": "no_torch_compile",
            "summary": "This PyTorch build does not expose torch.compile.",
            "recommended_path": "Upgrade to a modern stable PyTorch release before debugging fullgraph behavior.",
        }
    if not torch_info["pad_sequence_padding_side_kw"]:
        return {
            "status": "missing_padding_side_kw",
            "summary": "pad_sequence in this environment does not expose the padding_side keyword.",
            "recommended_path": "Upgrade PyTorch, then prefer pre-padding in DataLoader collate_fn for fullgraph workloads.",
        }
    return {
        "status": "ready_to_reproduce",
        "summary": "Environment has torch.compile and pad_sequence(..., padding_side=...).",
        "recommended_path": "If fullgraph=True still fails, move pad_sequence with List[Tensor] handling into collate_fn and compile only tensor-only forward paths.",
    }


def main():
    ap = argparse.ArgumentParser(description="Audit torch.compile/fullgraph compatibility around pad_sequence(..., padding_side=...).")
    ap.add_argument("--pretty", action="store_true", help="Kept for CLI compatibility; output is always pretty JSON.")
    args = ap.parse_args()
    _ = args.pretty

    torch_info = detect_torch()
    verdict = classify(torch_info)
    report = {
        "fullgraph_pad_compat": verdict,
        "error_signature": "torch.compile(fullgraph=True) fails on nn.utils.rnn.pad_sequence with padding_side while fullgraph=False succeeds",
        "script": "pt018_pad_fullgraph_audit.py",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch_info,
        "safe_next_step": "Review versions first; do not rewrite padding logic inside compiled forward unless you fully accept graph breaks and semantic maintenance cost.",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
