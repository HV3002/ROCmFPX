#!/usr/bin/env python3
"""Strix tune bed: predict Strix Halo token speed of a GGUF from a measured kernel profile.

Reads only the GGUF header (local file, or an https URL by HTTP range), maps every weight read per
generated token to the op that reads it (dense mat-vec, MoE expert mat-vec, fused up + gate), and
prices each op with the bandwidth measured on the Strix GPU (profile.py). Runs anywhere: the
speed numbers come from the profile, never from the machine running this script.

  python tools/strix-bed/strix_cost.py model.gguf --profile tools/strix-bed/profiles/8060s-vulkan.json
  python tools/strix-bed/strix_cost.py URL --swap 'ffn_down_exps=rocmiq1_s' --swap 'attn_.*=q4_0_rocmfp4'

The prediction covers weight reads only (no attention over the KV cache, no small ops); use
--overhead-ms for a measured fixed cost per token.
"""

import argparse
import json
import math
import os
import re
import struct
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'gguf-py'))
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402

TYPE_NAME = {int(t): t.name.lower() for t in GGMLQuantizationType}
BPW = {t.name.lower(): 8.0 * s / b for t, (b, s) in GGML_QUANT_SIZES.items()}
FUSED_GLU = {'rocmiq2_xxs', 'rocmiq1_s', 'iq3_xxs'}


class Reader:
    """Sequential reader over a GGUF header, fetching more of a URL on demand."""

    def __init__(self, src):
        self.src, self.buf, self.pos = src, b'', 0
        self.remote = src.startswith(('http://', 'https://'))
        self.f = None if self.remote else open(src, 'rb')
        self.need(1 << 20)

    def need(self, n):
        while len(self.buf) < self.pos + n:
            want = max(len(self.buf), 4 << 20)
            if self.f is None:
                req = urllib.request.Request(self.src, headers={
                    'Range': 'bytes=%d-%d' % (len(self.buf), len(self.buf) + want - 1), 'User-Agent': 'strix-bed'})
                chunk = urllib.request.urlopen(req, timeout=120).read()
            else:
                chunk = self.f.read(want)
            if not chunk:
                raise EOFError('GGUF header is truncated')
            self.buf += chunk

    def get(self, fmt):
        n = struct.calcsize('<' + fmt)
        self.need(n)
        v = struct.unpack_from('<' + fmt, self.buf, self.pos)[0]
        self.pos += n
        return v

    def string(self):
        n = self.get('Q')
        self.need(n)
        s = self.buf[self.pos:self.pos + n].decode('utf-8', 'replace')
        self.pos += n
        return s


SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def read_value(r, t):
    if t == 8:
        return r.string()
    if t == 9:
        et, n = r.get('I'), r.get('Q')
        vals = [read_value(r, et) for _ in range(n)]
        return vals if n <= 64 else len(vals)
    return r.get(SCALAR[t])


def read_header(src):
    r = Reader(src)
    if r.get('I') != 0x46554747:
        raise ValueError('not a GGUF file')
    r.get('I')
    n_tensors, n_kv = r.get('Q'), r.get('Q')
    kv = {}
    for _ in range(n_kv):
        k = r.string()
        kv[k] = read_value(r, r.get('I'))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.get('Q') for _ in range(r.get('I'))]
        t = r.get('I')
        r.get('Q')
        tensors.append((name, dims, TYPE_NAME.get(t, str(t))))
    return kv, tensors


class Profile:
    """Per op: us = launch_us + bytes / stream_gbs(type, kind, k); launch_us is the cost of a tiny dispatch."""

    def __init__(self, path, launch_us=None):
        self.data = json.load(open(path))
        small = [v for k, v in self.data.get('other_ops_us', {}).items() if k in ('ADD', 'GLU')]
        self.launch_us = launch_us if launch_us is not None else (sorted(small)[len(small) // 2] if small else 3.0)
        pts = {}
        for op in self.data['ops']:
            if op['us'] <= 0 or op['bytes'] <= 0:
                continue
            stream_us = max(op['us'] - self.launch_us, 0.5 * op['us'])
            pts.setdefault((op['type'], op['kind'], op['k']), []).append(op['bytes'] / stream_us / 1e3)
        self.curves = {}
        for (t, kind, k), v in pts.items():
            self.curves.setdefault((t, kind), []).append((k, sum(v) / len(v)))
        for v in self.curves.values():
            v.sort()

    def us(self, t, kind, k, nbytes):
        g, note = self.gbs(t, kind, k)
        return (self.launch_us + nbytes / g / 1e3 if g else None), g, note

    def gbs(self, t, kind, k):
        """Streaming GB/s for type t, op kind, row length k: log-k interpolation over the measured points."""
        note = ''
        for kd in ([kind, 'id', 'mv'] if kind != 'mv' else ['mv', 'id']):
            pts = self.curves.get((t, kd))
            if pts:
                if kd != kind:
                    note = '%s from %s' % (kind, kd)
                break
        else:
            return None, 'no profile data for %s' % t
        if len(pts) == 1 or k <= pts[0][0]:
            return pts[0][1], note
        if k >= pts[-1][0]:
            return pts[-1][1], note
        for (k0, g0), (k1, g1) in zip(pts, pts[1:]):
            if k0 <= k <= k1:
                if k0 == k1:
                    return max(g0, g1), note
                w = (math.log(k) - math.log(k0)) / (math.log(k1) - math.log(k0))
                return g0 + w * (g1 - g0), note
        return pts[-1][1], note


def classify(name):
    if 'exps' in name:
        return 'experts'
    if 'shexp' in name:
        return 'shared experts'
    if name.startswith('output'):
        return 'output head'
    if '.attn' in name:
        return 'attention'
    return 'dense ffn / other'


def plan_ops(kv, tensors, swaps, with_mtp):
    arch = kv.get('general.architecture', '')
    n_layer = int(kv.get(arch + '.block_count', 0))
    n_used = int(kv.get(arch + '.expert_used_count', 1) or 1)
    n_mtp = int(kv.get(arch + '.nextn_predict_layers', 0) or 0)
    main_layers = n_layer - n_mtp
    ops, skipped = [], 0
    by_name = {}
    for name, dims, t in tensors:
        for pat, nt in swaps:
            if re.search(pat, name):
                t = nt
        by_name[name] = (dims, t)
    for name, (dims, t) in by_name.items():
        m = re.match(r'blk\.(\d+)\.', name)
        if m and int(m.group(1)) >= main_layers and not with_mtp:
            skipped += 1
            continue
        if len(dims) < 2 or name.startswith(('token_embd', 'per_layer_token_embd')) or not name.endswith('.weight'):
            continue
        k = dims[0]
        if 'exps' in name and len(dims) == 3:
            kind, rows, e = 'id', dims[1], n_used
            if '_up_exps' in name or '_gate_exps' in name:
                other = name.replace('_up_exps', '_gate_exps') if '_up_exps' in name else name.replace('_gate_exps', '_up_exps')
                od = by_name.get(other)
                if od and od[1] == t and t in FUSED_GLU:
                    if '_gate_exps' in name:
                        continue  # priced together with up
                    kind, e = 'id_glu', 2 * n_used
        else:
            kind, rows, e = 'mv', 1, 1
            for d in dims[1:]:
                rows *= d
        ops.append({'name': name, 'type': t, 'kind': kind, 'k': k, 'rows': rows, 'e': e,
                    'bytes': k * rows * e * BPW.get(t, 16.0) / 8.0, 'class': classify(name)})
    return ops, {'arch': arch, 'layers': n_layer, 'mtp_layers': n_mtp, 'experts_used': n_used, 'skipped_mtp_tensors': skipped}


# non-matmul ops per layer, calibrated on real decode runs (8060S, Vulkan):
# deepseek41 from a community RADV run (45 ms per token, ~2,750 small dispatches),
# nemochonk from llama-bench tg on the PC (21.9 ms per token, 17.9 ms of it weights)
SMALL_OPS = {'deepseek41': 64, 'nemochonk': 36}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('gguf', help='local .gguf (first shard) or https URL')
    ap.add_argument('--profile', default=os.path.join(HERE, 'profiles', '8060s-vulkan.json'))
    ap.add_argument('--swap', action='append', default=[], help="REGEX=TYPE: price matching tensors as TYPE")
    ap.add_argument('--shard', action='append', default=[], help='more shards (their tensors are added)')
    ap.add_argument('--with-mtp', action='store_true', help='also price the MTP / nextn layers')
    ap.add_argument('--overhead-ms', type=float, default=0.0, help='fixed cost per token (sync, sampling)')
    ap.add_argument('--small-ops', type=int, default=None,
                    help='non-matmul ops per layer (norms, adds, rope, attention); default: measured per arch, else 16')
    ap.add_argument('--launch-us', type=float, default=None, help='cost of one tiny dispatch (default: from the profile)')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--by-tensor', action='store_true', help='also list cost per tensor name (layers merged)')
    args = ap.parse_args()

    prof = Profile(args.profile, args.launch_us)
    kv, tensors = read_header(args.gguf)
    for s in args.shard:
        tensors += read_header(s)[1]
    swaps = [(p.split('=', 1)[0], p.split('=', 1)[1]) for p in args.swap]
    ops, info = plan_ops(kv, tensors, swaps, args.with_mtp)

    total_us, total_bytes, notes = 0.0, 0.0, set()
    by_class, by_type, by_tensor = {}, {}, {}
    for op in ops:
        us, g, note = prof.us(op['type'], op['kind'], op['k'], op['bytes'])
        if note:
            notes.add('%s: %s' % (op['type'], note))
        if us is None:
            us = prof.launch_us + op['bytes'] / 200.0 / 1e3
        op['us'] = us
        total_us += op['us']
        total_bytes += op['bytes']
        op['group'] = re.sub(r'blk\.\d+\.', 'blk.N.', op['name']) + ' ' + op['type']
        for d, key in ((by_class, op['class']), (by_type, op['type'] + ' ' + op['kind']), (by_tensor, op['group'])):
            c = d.setdefault(key, [0.0, 0.0])
            c[0] += op['bytes']
            c[1] += op['us']
    if args.small_ops is None:
        args.small_ops = SMALL_OPS.get(info['arch'], 16)
    small_ms = args.small_ops * (info['layers'] - info['mtp_layers']) * prof.launch_us / 1e3
    weights_ms = total_us / 1e3
    ms = weights_ms + small_ms + args.overhead_ms
    res = {
        'weights_ms': round(weights_ms, 2), 'small_ops_ms': round(small_ms, 2), 'launch_us': prof.launch_us,
        'model': info, 'profile': {'created': prof.data['created'], 'device': prof.data['host'].get('device', ''),
                                   'power_mode': prof.data['host'].get('power_mode', ''), 'build': prof.data['build']},
        'gb_per_token': round(total_bytes / 1e9, 3), 'ms_per_token': round(ms, 2), 'tok_per_s': round(1e3 / ms, 1),
        'by_class': {k: {'gb': round(v[0] / 1e9, 3), 'ms': round(v[1] / 1e3, 2)} for k, v in by_class.items()},
        'by_type': {k: {'gb': round(v[0] / 1e9, 3), 'ms': round(v[1] / 1e3, 2), 'gbs': round(v[0] / v[1] / 1e3, 0)}
                    for k, v in by_type.items()},
        'by_tensor': {k: {'gb': round(v[0] / 1e9, 3), 'ms': round(v[1] / 1e3, 2)} for k, v in by_tensor.items()},
        'notes': sorted(notes),
    }
    if args.json:
        print(json.dumps(res, indent=1))
        return
    print('model: %s, %d layers (%d MTP), %d experts used' % (info['arch'], info['layers'], info['mtp_layers'], info['experts_used']))
    print('profile: %s | %s | power %s | build %s%s' % (res['profile']['device'], res['profile']['created'],
          res['profile']['power_mode'] or '?', prof.data['build']['commit'], ' (dirty)' if prof.data['build']['dirty'] else ''))
    print('weights read per token: %.3f GB in %.2f ms (%d matmul ops, %.1f us per dispatch)' % (
        res['gb_per_token'], weights_ms, len(ops), prof.launch_us))
    print('+ %d small ops per layer: %.2f ms%s -> %.2f ms per token -> %.1f tok/s (no KV-cache reads)' % (
        args.small_ops, small_ms, ' + %.1f ms fixed' % args.overhead_ms if args.overhead_ms else '', ms, res['tok_per_s']))
    print('\n%-22s %9s %9s %6s' % ('class', 'GB', 'ms', 'share'))
    for k, v in sorted(by_class.items(), key=lambda x: -x[1][1]):
        print('%-22s %9.3f %9.2f %5.0f%%' % (k, v[0] / 1e9, v[1] / 1e3, 100 * v[1] / total_us))
    print('\n%-28s %9s %9s %7s' % ('type / op', 'GB', 'ms', 'GB/s'))
    for k, v in sorted(by_type.items(), key=lambda x: -x[1][1]):
        print('%-28s %9.3f %9.2f %7.0f' % (k, v[0] / 1e9, v[1] / 1e3, v[0] / v[1] / 1e3))
    if args.by_tensor:
        print('\n%-50s %9s %9s' % ('tensor (all layers) / type', 'GB', 'ms'))
        for k, v in sorted(by_tensor.items(), key=lambda x: -x[1][1]):
            print('%-50s %9.3f %9.2f' % (k, v[0] / 1e9, v[1] / 1e3))
    for n in sorted(notes):
        print('note:', n)


if __name__ == '__main__':
    main()
