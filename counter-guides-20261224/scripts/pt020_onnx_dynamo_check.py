#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys

TARGET = "aten::_transformer_encoder_layer_fwd"
OUTPUT_FIELD = "onnx_fused_op_hits"


def env_flag(name):
    v = os.environ.get(name)
    return None if v is None else str(v)


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose ONNX export risk around fused Transformer encoder ops."
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="reserved flag for automation; output is always JSON",
    )
    args = parser.parse_args()

    report = {
        "case_id": "pt_020",
        "error_signature": "Exporting the operator 'aten::_transformer_encoder_layer_fwd' to ONNX opset version 17 is not supported",
        OUTPUT_FIELD: [],
        "recommendation": "Prefer torch.onnx.export(..., dynamo=True, report=True); if fused transformer path remains, decompose encoder layers into standard ops before export and define dynamic shapes.",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_available": False,
        "torch": {},
        "env_hints": {
            "PYTORCH_JIT": env_flag("PYTORCH_JIT"),
            "TORCH_DISABLE_COMPOSABLE_KERNELS": env_flag("TORCH_DISABLE_COMPOSABLE_KERNELS"),
        },
    }

    try:
        import torch  # type: ignore

        report["torch_available"] = True
        report["torch"] = {
            "version": getattr(torch, "__version__", None),
            "cuda": getattr(torch.version, "cuda", None),
            "git_version": getattr(torch.version, "git_version", None),
            "mha_fastpath_getter": hasattr(getattr(torch, "backends", object()), "mha") and hasattr(torch.backends.mha, "get_fastpath_enabled"),
            "onnx_export_symbol": hasattr(torch.onnx, "export"),
        }
        if report["torch"]["mha_fastpath_getter"]:
            try:
                report["torch"]["mha_fastpath_enabled"] = bool(torch.backends.mha.get_fastpath_enabled())
            except Exception as e:
                report["torch"]["mha_fastpath_enabled_error"] = repr(e)

        try:
            names = []
            ops = getattr(torch.ops, "aten", None)
            if ops is not None:
                names = [n for n in dir(ops) if "transformer" in n.lower()]
            hits = [f"aten::{n}" for n in names if n == "_transformer_encoder_layer_fwd"]
            report[OUTPUT_FIELD] = hits
        except Exception as e:
            report["operator_scan_error"] = repr(e)

        report["risk_summary"] = (
            "fused_transformer_op_visible" if TARGET in report[OUTPUT_FIELD] else "fused_transformer_op_not_visible"
        )
    except Exception as e:
        report["torch_import_error"] = repr(e)
        report["risk_summary"] = "torch_unavailable"

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
