#!/usr/bin/env python3
import argparse, json, os, platform, sys


def main():
    p = argparse.ArgumentParser(
        description="Audit common CPU-visible causes behind PyTorch CUDA device-side assert failures."
    )
    p.add_argument("--num-classes", type=int, default=None, help="Expected class count for CE/NLL targets")
    p.add_argument("--targets", nargs="*", type=int, default=None, help="Integer targets to validate")
    p.add_argument("--vocab-size", type=int, default=None, help="Expected upper bound for embedding/token ids")
    p.add_argument("--token-ids", nargs="*", type=int, default=None, help="Token ids to validate")
    p.add_argument("--bce-targets", nargs="*", type=float, default=None, help="BCE targets expected in [0,1]")
    args = p.parse_args()

    report = {
        "script": os.path.basename(__file__),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_available": False,
        "torch_version": None,
        "cuda_available": None,
        "device_count": None,
        "label_index_range_violations": [],
        "token_id_range_violations": [],
        "bce_target_range_violations": [],
        "notes": [
            "This script is read-only and does not modify environment variables.",
            "A device-side assert usually requires fixing bad inputs and restarting the process."
        ]
    }

    try:
        import torch  # type: ignore
        report["torch_available"] = True
        report["torch_version"] = torch.__version__
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception as e:
        report["notes"].append(f"torch import failed: {e}")

    if args.num_classes is not None and args.targets is not None:
        bad = []
        for i, t in enumerate(args.targets):
            if t < 0 or t >= args.num_classes:
                bad.append({"position": i, "value": t, "valid_range": [0, args.num_classes - 1]})
        report["label_index_range_violations"] = bad

    if args.vocab_size is not None and args.token_ids is not None:
        bad = []
        for i, t in enumerate(args.token_ids):
            if t < 0 or t >= args.vocab_size:
                bad.append({"position": i, "value": t, "valid_range": [0, args.vocab_size - 1]})
        report["token_id_range_violations"] = bad

    if args.bce_targets is not None:
        bad = []
        for i, t in enumerate(args.bce_targets):
            if not (0.0 <= t <= 1.0):
                bad.append({"position": i, "value": t, "valid_range": [0.0, 1.0]})
        report["bce_target_range_violations"] = bad

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
