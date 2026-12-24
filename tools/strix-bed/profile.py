#!/usr/bin/env python3
"""Strix tune bed: measure per-op kernel times on this GPU and write a profile (JSON).

Run it on the Strix Halo machine (Radeon 8060S). The profile holds the real token-generation
cost of every weight type at real model shapes, so strix_cost.py can predict Strix speed
anywhere (a CPU cluster included) without timing anything there.

  python tools/strix-bed/profile.py --bin build-vk/bin/test-backend-ops --out tools/strix-bed/profiles/8060s-vulkan.json

The weights are synthetic and live only in GPU memory: nothing is downloaded.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'gguf-py'))
from gguf.constants import GGML_QUANT_SIZES  # noqa: E402

BPW = {t.name.lower(): 8.0 * s / b for t, (b, s) in GGML_QUANT_SIZES.items()}

DEFAULT_TYPES = [
    'q8_0', 'q6_K', 'q5_K', 'q4_K', 'q4_0', 'iq4_xs', 'iq4_nl', 'mxfp4', 'q3_K', 'iq3_s', 'iq3_xxs',
    'q2_K', 'iq2_s', 'iq2_xs', 'iq2_xxs', 'iq1_m', 'iq1_s', 'tq2_0',
    'q8_0_rocmfpx', 'q6_0_rocmfpx', 'q4_0_rocmfp4', 'q4_0_rocmfp4_fast', 'q3_0_rocmfpx', 'q2_0_rocmfpx',
    'q2_0_rocmfpl', 'q1_0_rocmfpt', 'q1_0_rocmfpg', 'rocmiq2_xxs', 'rocmiq1_s',
]

# dense pairs mv:K:M:L (both K->M and M->K are timed) and MoE layers moe:H:F:E:L:G (E experts used,
# G = 1 for gate + SWIGLU); L is set so every chain is far larger than the 32 MB Infinity Cache
DEFAULT_SHAPES = ';'.join([
    'mv:5120:2304:24', 'mv:4096:1536:40', 'mv:2048:7168:20', 'mv:768:4096:64', 'mv:6144:16384:4',
    'moe:5120:2304:6:16:1', 'moe:768:4096:10:29:0', 'moe:1536:7168:10:16:0', 'moe:2048:512:8:40:1',
    'moe:4096:1536:8:24:1', 'moe:2048:768:8:48:1',
])

OP_RE = re.compile(r'^((?:[A-Z_0-9]+ )*?)(MUL_MAT_ID_VEC|MUL_MAT_VEC|MUL_MAT_ID|MUL_MAT) (\w+) '
                   r'm=(\d+) n=(\d+) k=(\d+)(?: n_expert=(\d+))?: (\d+) x ([\d.]+) us')
OTHER_RE = re.compile(r'^([A-Z][A-Z_0-9 ]*?)(?: [a-z][^:]*)?: (\d+) x ([\d.]+) us')
CHAIN_RE = re.compile(r'(STRIX_(?:MOE|DENSE)\([^)]*\)):\s+\d+ runs -\s+([\d.]+) us/run')
DEV_RE = re.compile(r'ggml_vulkan: 0 = (.*)')


def run(cmd, env=None, timeout=900):
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors='replace', timeout=timeout)
        return p.stdout + p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        print('run failed: %s' % e, file=sys.stderr)
        return 'ERROR: %s' % e


def host_snapshot(device_line):
    snap = {
        'device': device_line,
        'os': platform.platform(),
        'cpu': platform.processor(),
        'python': platform.python_version(),
    }
    vi = run(['vulkaninfo', '--summary'], timeout=60)
    for key in ('apiVersion', 'driverVersion', 'driverName', 'driverInfo', 'deviceName'):
        m = re.search(r'^\s*%s\s*=\s*(.*)$' % key, vi, re.M)
        if m:
            snap['vulkan_' + key] = m.group(1).strip()
    if os.name == 'nt':
        ps = run(['powershell', '-NoProfile', '-Command',
                  '(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_VideoController).DriverVersion; '
                  '[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)'], timeout=60)
        lines = [x.strip() for x in ps.splitlines() if x.strip()]
        if len(lines) >= 3:
            snap['cpu'], snap['gpu_driver'], snap['os_visible_ram_gb'] = lines[0], lines[1], lines[2]
        # G-Helper power mode (ASUS laptops): 0 balanced, 1 turbo, 2 silent
        cfg = os.path.join(os.environ.get('APPDATA', ''), 'GHelper', 'config.json')
        if os.path.exists(cfg):
            try:
                mode = json.load(open(cfg)).get('performance_mode')
                snap['power_mode'] = {0: 'balanced', 1: 'turbo', 2: 'silent'}.get(mode, str(mode))
            except (OSError, ValueError):
                pass
    else:
        for path in ('/sys/class/drm/card0/device/power_dpm_force_performance_level',
                     '/sys/class/drm/card1/device/power_dpm_force_performance_level'):
            if os.path.exists(path):
                snap['power_dpm'] = open(path).read().strip()
        snap['kernel'] = platform.release()
    return snap


def build_snapshot(repo):
    head = run(['git', '-C', repo, 'rev-parse', 'HEAD'], timeout=60).strip()
    diff = run(['git', '-C', repo, 'diff', 'HEAD'], timeout=60)
    return {
        'commit': head[:12],
        'dirty': bool(diff.strip()),
        'diff_sha': hashlib.sha256(diff.encode()).hexdigest()[:12] if diff.strip() else '',
    }


def parse(text, samples, other, chains):
    for line in text.splitlines():
        m = OP_RE.match(line)
        if m:
            prefix, op, t, M, N, K, E, _cnt, us = m.groups()
            if 'GLU' in prefix:
                kind = 'id_glu'
            elif 'ID' in op:
                kind = 'id'
            else:
                kind = 'mv' if op.endswith('VEC') else 'mm'
            key = (kind, t.lower(), int(M), int(K), int(E) if E else 1, int(N))
            samples.setdefault(key, []).append(float(us))
            continue
        m = CHAIN_RE.search(line)
        if m:
            chains.setdefault(m.group(1), []).append(float(m.group(2)))
            continue
        m = OTHER_RE.match(line)
        if m and not line.startswith(('ggml_', 'Testing', 'Backend')):
            other.setdefault(m.group(1).strip(), []).append(float(m.group(3)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bin', required=True, help='test-backend-ops binary (fork build with the STRIX perf cases)')
    ap.add_argument('--backend', default='Vulkan0')
    ap.add_argument('--types', default=','.join(DEFAULT_TYPES))
    ap.add_argument('--shapes', default=DEFAULT_SHAPES)
    ap.add_argument('--tokens', type=int, default=1, help='tokens per step: 1 = decode, 512 = prompt')
    ap.add_argument('--reps', type=int, default=1, help='runs per type (medians are kept)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--repo', default=os.path.join(HERE, '..', '..'))
    ap.add_argument('--label', default='', help='what was measured, e.g. the kernel set of --bin')
    args = ap.parse_args()

    samples, other, chains = {}, {}, {}
    device = ''
    types = [t for t in args.types.split(',') if t]
    for i, t in enumerate(types):
        for r in range(args.reps):
            env = dict(os.environ, GGML_STRIX_TYPES=t, GGML_STRIX_SHAPES=args.shapes, GGML_STRIX_T=str(args.tokens),
                       GGML_VK_PERF_LOGGER='1', GGML_VK_PERF_LOGGER_FREQUENCY='50')
            out = run([os.path.abspath(args.bin), 'perf', '-b', args.backend], env=env)
            out = re.sub(r'\x1b\[[0-9;]*m', '', out)
            if not device:
                m = DEV_RE.search(out)
                device = m.group(1).strip() if m else ''
            parse(out, samples, other, chains)
            print('[%d/%d] %s rep %d: %d op shapes so far' % (i + 1, len(types), t, r + 1, len(samples)), flush=True)

    ops = []
    for (kind, t, M, K, E, N), v in sorted(samples.items()):
        us = statistics.median(v)
        nbytes = M * K * E * (2 if kind == 'id_glu' else 1) * BPW.get(t, 0.0) / 8.0
        ops.append({'kind': kind, 'type': t, 'm': M, 'k': K, 'e': E, 'n': N, 'us': round(us, 2),
                    'bytes': int(nbytes), 'gbs': round(nbytes / us / 1e3, 1) if us > 0 else 0.0, 'samples': len(v)})
    prof = {
        'schema': 1,
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'label': args.label,
        'backend': args.backend,
        'tokens': args.tokens,
        'host': host_snapshot(device),
        'build': build_snapshot(args.repo),
        'shapes': args.shapes,
        'ops': ops,
        'other_ops_us': {k: round(statistics.median(v), 2) for k, v in sorted(other.items())},
        'chains_us': {k: round(statistics.median(v), 1) for k, v in sorted(chains.items())},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(prof, f, indent=1)
    print('wrote %s: %d op shapes, %d types' % (args.out, len(ops), len(types)))


if __name__ == '__main__':
    main()
