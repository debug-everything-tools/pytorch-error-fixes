#!/usr/bin/env python3
import argparse, json, os, platform, re, sys

def parse_alloc_conf(value):
    items = {}
    if not value:
        return items
    for part in value.split(','):
        part = part.strip()
        if not part:
            continue
        if ':' in part:
            k, v = part.split(':', 1)
            items[k.strip()] = v.strip()
        else:
            items[part] = True
    return items

def truthy(v):
    return str(v).strip().lower() in {'1', 'true', 'yes', 'on'}

def main():
    ap = argparse.ArgumentParser(
        description='Read-only audit for CUDA allocator config around expandable segments assertions.'
    )
    ap.add_argument('--pretty', action='store_true', help='Pretty-print JSON output')
    args = ap.parse_args()

    torch_info = {'installed': False}
    cuda_info = {'available': False}
    try:
        import torch  # type: ignore
        torch_info['installed'] = True
        torch_info['version'] = getattr(torch, '__version__', None)
        torch_info['cuda_compiled_version'] = getattr(torch.version, 'cuda', None)
        cuda_info['available'] = bool(torch.cuda.is_available())
        cuda_info['device_count'] = int(torch.cuda.device_count()) if cuda_info['available'] else 0
        if cuda_info['available']:
            cuda_info['device_name_0'] = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            cuda_info['device_capability_0'] = f'{cap[0]}.{cap[1]}'
    except Exception as e:
        torch_info['import_error'] = f'{type(e).__name__}: {e}'

    env_cuda = os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')
    env_legacy = os.environ.get('PYTORCH_ALLOC_CONF', '')
    parsed_cuda = parse_alloc_conf(env_cuda)
    parsed_legacy = parse_alloc_conf(env_legacy)
    report = {
        'platform': {
            'python': sys.version.split()[0],
            'os': platform.platform(),
            'executable': sys.executable,
        },
        'torch': torch_info,
        'cuda': cuda_info,
        'environment': {
            'PYTORCH_CUDA_ALLOC_CONF': env_cuda,
            'PYTORCH_ALLOC_CONF': env_legacy,
        },
        'alloc_conf_segment_flags': {
            'has_pytorch_cuda_alloc_conf': bool(env_cuda),
            'has_legacy_pytorch_alloc_conf': bool(env_legacy),
            'expandable_segments_in_cuda_alloc_conf': parsed_cuda.get('expandable_segments'),
            'expandable_segments_in_legacy_alloc_conf': parsed_legacy.get('expandable_segments'),
            'max_split_size_mb_in_cuda_alloc_conf': parsed_cuda.get('max_split_size_mb'),
            'backend_in_cuda_alloc_conf': parsed_cuda.get('backend'),
            'mixed_expandable_segments_and_max_split_size_mb': (
                'expandable_segments' in parsed_cuda and 'max_split_size_mb' in parsed_cuda
            ),
            'legacy_and_current_conf_both_set': bool(env_cuda and env_legacy),
            'suggested_read_only_conclusion': (
                'audit allocator config first; avoid mixing expandable_segments with max_split_size_mb; '
                'if assertion persists, test default allocator or backend:cudaMallocAsync in a minimal repro'
            ),
        }
    }
    print(json.dumps(report, indent=2 if args.pretty or True else None))

if __name__ == '__main__':
    main()
