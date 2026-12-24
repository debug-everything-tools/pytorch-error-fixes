#!/usr/bin/env python3
import argparse
import json
import platform
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Audit PyTorch ONNX export readiness for aten::fft_fft2 without changing the environment."
    )
    parser.add_argument("--opset", type=int, default=17, help="Target ONNX opset to inspect (default: 17)")
    args = parser.parse_args()

    report = {
        "error_signature": "Exporting the operator 'aten::fft_fft2' to ONNX opset version 17 is not supported.",
        "target_opset": args.opset,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_imported": False,
        "torch_version": None,
        "cuda_available": None,
        "cuda_version": None,
        "device_count": None,
        "onnx_fft_opset_gaps": {
            "operator": "aten::fft_fft2",
            "target_opset": args.opset,
            "custom_symbolic_api_present": None,
            "exporter_public_probe": [],
            "likely_gap": True,
            "summary": "PyTorch importer unavailable; cannot inspect exporter APIs.",
            "next_action": "Prefer registering a custom symbolic for aten::fft_fft2 or rewriting the FFT boundary into ONNX-supported primitive ops, then validate numerically with ONNX Runtime."
        }
    }

    try:
        import torch  # type: ignore
        report["torch_imported"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["cuda_version"] = getattr(torch.version, "cuda", None)
        report["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0

        gaps = report["onnx_fft_opset_gaps"]
        gaps["summary"] = "No direct public proof of built-in aten::fft_fft2 ONNX support was found from safe runtime probes."

        register_api = getattr(getattr(torch, "onnx", object()), "register_custom_op_symbolic", None)
        gaps["custom_symbolic_api_present"] = callable(register_api)

        public_paths = [
            "torch.onnx.register_custom_op_symbolic",
            "torch.onnx.export",
            "torch.fft.fft2"
        ]
        for item in public_paths:
            module_name, attr_name = item.rsplit('.', 1)
            obj = torch
            for part in module_name.split('.')[1:]:
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            gaps["exporter_public_probe"].append({"path": item, "present": hasattr(obj, attr_name) if obj is not None else False})

        if args.opset != 17:
            gaps["summary"] = (
                "Changing opset alone is not evidence of support; aten::fft_fft2 export still depends on exporter translation coverage, "
                "complex-number handling, and backend compatibility."
            )
    except Exception as exc:
        report["onnx_fft_opset_gaps"]["summary"] = f"Torch probe failed: {type(exc).__name__}: {exc}"

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
