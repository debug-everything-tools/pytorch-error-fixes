"""Inspect this interpreter's torch resolution without importing torch."""
import importlib.util
import sys


def inspect_origin():
    spec = importlib.util.find_spec("torch")
    locations = spec.submodule_search_locations if spec else None
    return {
        "python": sys.executable,
        "torch_origin": spec.origin if spec else None,
        "package_dirs": list(locations or []),
        "already_loaded": "torch" in sys.modules,
    }


if __name__ == "__main__":
    for field, value in inspect_origin().items():
        print(f"{field} = {value}")
