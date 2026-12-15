#!/usr/bin/env python3
"""Fit a large MoE model into the GPU memory of a Strix Halo machine.

  strix_fit.py plan  RECIPE MODEL.gguf            sizes of every build, and the most experts that fit the budget
  strix_fit.py prune STATS KEEP IN.gguf OUT.gguf  drop routed experts (split files: give part 1)
  strix_fit.py join  PREFIX PART.gguf...           separately made parts (backbone, Engram) as one split model
  strix_fit.py run   RECIPE --work DIR --bin DIR  convert, imatrix, prune, quantize and test; safe to restart

See README.md for the recipe format.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType  # noqa: E402

GIB = 2 ** 30
REPO = Path(__file__).resolve().parents[2]

# tensors with one slice per expert on the last ggml axis (the first numpy axis)
EXPERT_RE = re.compile(r"^blk\.(\d+)\.(ffn_\w+_exps\.\w+|ffn_gate_inp\.weight|exp_probs_b(_\w+)?\.bias|ffn_post_exp_norm\.weight)$")
IMATRIX_EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_\w+_exps\.weight\.(in_sum2|in_sum|counts)$")
# llama-quantize keeps these at their source type
KEEP_TYPE_RE = re.compile(r"_norm|ffn_gate_inp|exp_probs_b|engram_gate|\.bias$|\.scale$")


class Tensor(NamedTuple):
    name: str
    shape: tuple[int, ...]  # ggml order
    type: GGMLQuantizationType


def part_paths(first: Path) -> list[Path]:
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", str(first))
    if not m:
        return [first]
    n = int(m.group(2))
    return [Path(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def read_header(path: Path) -> tuple[dict[str, Any], list[Tensor]]:
    """Key/values and tensor infos only, so a downloaded header is enough (GGUFReader needs the whole file)."""
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        def num(c: str) -> Any:
            return struct.unpack("<" + c, f.read(struct.calcsize(c)))[0]

        def text() -> str:
            return f.read(num("Q")).decode("utf-8", "replace")

        def value(t: int) -> Any:
            if t == 8:
                return text()
            if t == 9:
                et, n = num("I"), num("Q")
                return [value(et) for _ in range(n)]
            return num(fmt[t])

        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        num("I")
        n_tensors, n_kv = num("Q"), num("Q")
        kv = {}
        for _ in range(n_kv):
            key = text()
            kv[key] = value(num("I"))
        tensors = []
        for _ in range(n_tensors):
            name = text()
            shape = tuple(num("Q") for _ in range(num("I")))
            tensors.append(Tensor(name, shape, GGMLQuantizationType(num("I"))))
            num("Q")
    return kv, tensors


def read_model(first: Path) -> tuple[dict[str, Any], list[Tensor]]:
    kv: dict[str, Any] = {}
    tensors: list[Tensor] = []
    for i, p in enumerate(part_paths(first)):
        k, t = read_header(p)
        if i == 0:
            kv = k
        tensors += t
    return kv, tensors


def tensor_bytes(shape: tuple[int, ...], qtype: GGMLQuantizationType) -> int:
    block, size = GGML_QUANT_SIZES[qtype]
    if shape[0] % block:
        raise SystemExit(f"row of {shape[0]} does not fit {qtype.name} blocks of {block}")
    n = size * (shape[0] // block)
    for d in shape[1:]:
        n *= d
    return n


def expert_count(kv: dict[str, Any]) -> int:
    return int(kv.get(f"{kv['general.architecture']}.expert_count", 0))


# ---- plan ----

def build_type(t: Tensor, build: dict[str, Any]) -> GGMLQuantizationType:
    if len([d for d in t.shape if d > 1]) < 2 or KEEP_TYPE_RE.search(t.name):
        return t.type
    for pattern, name in build["types"].items():
        if re.search(pattern, t.name):
            return GGMLQuantizationType[name.upper()]
    return GGMLQuantizationType[build.get("default_type", "Q8_0").upper()]


def build_size(tensors: list[Tensor], n_expert: int, build: dict[str, Any], keep: int) -> tuple[int, int]:
    """(GPU bytes, bytes that stay on the SSD)"""
    ssd_re = [re.compile(p) for p in build.get("ssd_tensors", [])]
    gpu = ssd = 0
    for t in tensors:
        shape = t.shape
        if EXPERT_RE.match(t.name) and shape[-1] == n_expert:
            shape = (*shape[:-1], keep)
        qtype = build_type(t, build)
        n = tensor_bytes(shape, qtype)
        if any(p.search(t.name) for p in ssd_re):
            ssd += n
        else:
            gpu += n
    return gpu, ssd


def most_experts(tensors: list[Tensor], n_expert: int, build: dict[str, Any], budget: float) -> int:
    lo, hi = 0, n_expert
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if build_size(tensors, n_expert, build, mid)[0] <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def cmd_plan(a: argparse.Namespace) -> None:
    recipe = json.loads(Path(a.recipe).read_text(encoding="utf-8"))
    kv, tensors = read_model(Path(a.model))
    n_expert = expert_count(kv)
    budget = recipe["gpu_gib"] * GIB
    print(f"{'build':<28}{'experts':>12}{'GPU GiB':>10}{'SSD GiB':>10}{'most experts in ' + str(recipe['gpu_gib']) + ' GiB':>30}")
    for b in recipe["builds"]:
        gpu, ssd = build_size(tensors, n_expert, b, b["keep"])
        best = most_experts(tensors, n_expert, b, budget)
        note = "" if gpu <= budget else "  TOO BIG"
        print(f"{b['name']:<28}{str(b['keep']) + '/' + str(n_expert):>12}{gpu / GIB:>10.2f}{ssd / GIB:>10.2f}{best:>30}{note}")


# ---- prune ----

def choose_experts(stats: Path, keep: int, score: str) -> tuple[dict[int, list[int]], dict[int, float], int]:
    """stats: TSV of llama-imatrix --expert-stats (layer expert tokens count sum_g sum_gn sum_n)"""
    rows = np.loadtxt(stats, skiprows=1, ndmin=2)
    n_expert = int(rows[:, 1].max()) + 1
    if not 0 < keep <= n_expert:
        raise SystemExit(f"keep {keep} is not in 1..{n_expert}")
    sets, share = {}, {}
    for il in sorted({int(x) for x in rows[:, 0]}):
        r = rows[rows[:, 0] == il]
        r = r[np.argsort(r[:, 1])]
        if len(r) != n_expert:
            raise SystemExit(f"layer {il}: {len(r)} experts in the stats, expected {n_expert}")
        count, sum_g, sum_gn = r[:, 3], r[:, 4], r[:, 5]
        value = {"reap": np.divide(sum_gn, count, out=np.zeros_like(sum_gn), where=count > 0),
                 "freq": count, "weight": sum_g, "contrib": sum_gn}[score]
        sets[il] = sorted(int(e) for e in np.argsort(-value, kind="stable")[:keep])
        share[il] = float(count[sets[il]].sum() / max(count.sum(), 1))
    return sets, share, n_expert


def rewrite(src: Path, dst: Path, sets: dict[int, list[int]] | None, n_expert: int, expert_re: re.Pattern[str], strict: bool,
            split: tuple[int, int, int] | None = None, extra_kv: dict[str, str] | None = None) -> None:
    """Copy src to dst keeping only the experts in sets (None: keep everything). split = (index, count, total tensors)
    writes the split.* keys, so separately made parts load as one model; extra_kv adds string keys."""
    r = gguf.GGUFReader(src)
    arch_field = r.fields.get("general.architecture")
    arch = arch_field.contents() if arch_field is not None else ""
    w = gguf.GGUFWriter(dst, arch, endianess=r.endianess)
    w.kv_data[0].pop("general.architecture", None)  # copied with the other fields, in source order
    w.data_alignment = r.alignment
    for key, field in r.fields.items():
        if key.startswith("GGUF.") or (split and key.startswith("split.")) or key in (extra_kv or {}):
            continue
        val = len(next(iter(sets.values()))) if sets and key == f"{arch}.expert_count" else field.contents()
        sub = field.types[-1] if field.types[0] == GGUFValueType.ARRAY else None
        w.add_key_value(key, val, field.types[0], sub_type=sub)
    for key, val in (extra_kv or {}).items():
        w.add_key_value(key, val, GGUFValueType.STRING)
    if split:
        w.add_key_value("split.no", split[0], GGUFValueType.UINT16)
        w.add_key_value("split.count", split[1], GGUFValueType.UINT16)
        w.add_key_value("split.tensors.count", split[2], GGUFValueType.INT32)
    plan = []
    for t in r.tensors:
        m = expert_re.match(t.name) if sets is not None else None
        idx = None
        if m:
            il = int(m.group(1))
            if il not in sets:
                raise SystemExit(f"{t.name}: no expert stats for layer {il}")
            if t.data.shape[0] != n_expert:
                raise SystemExit(f"{t.name}: expert axis {t.data.shape[0]} != {n_expert}")
            idx = np.asarray(sets[il])
        elif strict and sets is not None and re.match(r"blk\.\d+\..*(exp|gate_inp)", t.name) and n_expert in t.shape and "shexp" not in t.name:
            raise SystemExit(f"{t.name}: looks like a per-expert tensor, but is not in EXPERT_RE")
        shape = t.data.shape if idx is None else (len(idx), *t.data.shape[1:])
        n_bytes = int(t.n_bytes) if idx is None else int(t.n_bytes) // n_expert * len(idx)
        w.add_tensor_info(t.name, shape, t.data.dtype, n_bytes, raw_dtype=t.tensor_type)
        plan.append((t, idx))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t, idx in plan:
        w.write_tensor_data(t.data if idx is None else np.ascontiguousarray(t.data[idx]), tensor_endianess=r.endianess)
    w.close()


def prune(stats: Path, keep: int, score: str, model: Path, out: Path, imatrix: list[str] | None, keep_file: Path | None) -> None:
    sets, share, n_expert = choose_experts(stats, keep, score)
    values = list(share.values())
    print(f"keep {keep}/{n_expert} experts in {len(sets)} layers ({score}); routed share kept: "
          f"min {min(values):.4f} mean {sum(values) / len(values):.4f}", flush=True)
    if keep_file:
        keep_file.write_text(json.dumps({"score": score, "keep": keep, "sets": sets, "kept_share": share}), encoding="utf-8")
    if imatrix:
        rewrite(Path(imatrix[0]), Path(imatrix[1]), sets, n_expert, IMATRIX_EXPERT_RE, strict=False)
    src = part_paths(model)
    dst = [out] if len(src) == 1 else [out.with_name(f"{out.stem}-{i:05d}-of-{len(src):05d}.gguf") for i in range(1, len(src) + 1)]
    for s, d in zip(src, dst):
        rewrite(s, d, sets, n_expert, EXPERT_RE, strict=True)
        print(f"{d.name}: {s.stat().st_size / GIB:.2f} -> {d.stat().st_size / GIB:.2f} GiB", flush=True)


def join(parts: list[Path], prefix: str, template: Path | None) -> list[Path]:
    """Write parts (single GGUF files made separately, e.g. a backbone and an Engram table) as one split model
    PREFIX-0000i-of-0000n.gguf. Keys come from the first part; a part that is already a split is rewritten."""
    n = len(parts)
    total = sum(len(gguf.GGUFReader(p).tensors) for p in parts)
    extra = {}
    if template:
        kv, _ = read_header(parts[0])
        if "tokenizer.chat_template" not in kv:
            extra["tokenizer.chat_template"] = template.read_text(encoding="utf-8")
    out = []
    for i, p in enumerate(parts):
        d = Path(f"{prefix}-{i + 1:05d}-of-{n:05d}.gguf")
        rewrite(p, d, None, 0, EXPERT_RE, strict=False, split=(i, n, total), extra_kv=extra if i == 0 else None)
        print(f"{d.name}: {d.stat().st_size / GIB:.2f} GiB", flush=True)
        out.append(d)
    return out


def cmd_join(a: argparse.Namespace) -> None:
    join([Path(p) for p in a.parts], a.prefix, Path(a.add_template) if a.add_template else None)


def cmd_prune(a: argparse.Namespace) -> None:
    prune(Path(a.stats), a.keep, a.score, Path(a.model), Path(a.out), a.imatrix, Path(a.keep_file) if a.keep_file else None)


# ---- run ----

class Runner:
    """Runs named steps once. A step runs again when its command or an input step changed, so a new recipe is never
    mixed with old files. Outputs get their final name only after the command succeeded."""

    def __init__(self, work: Path, reserve_gib: float, dry_run: bool):
        self.work, self.reserve, self.dry_run = work, reserve_gib * GIB, dry_run
        self.logs = work / "logs"
        self.state_file = work / "state.json"
        self.state: dict[str, dict[str, Any]] = {}
        if self.state_file.exists():
            self.state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.nice = [x for tool in (["ionice", "-c", "3"], ["nice", "-n", "15"]) if shutil.which(tool[0]) for x in tool]

    def say(self, msg: str) -> None:
        line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        if not self.dry_run:
            with open(self.logs / "status.txt", "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def step(self, name: str, cmd: list[str], outputs: list[Path], needs: list[str], need_bytes: int = 0,
             env: dict[str, str] | None = None, inputs: list[Path] | None = None) -> str:
        stamps = [f"{p}:{p.stat().st_size}:{p.stat().st_mtime_ns}" if p.exists() else str(p) for p in inputs or []]
        key = hashlib.sha256(json.dumps([cmd, env, stamps, [self.state.get(n, {}).get("key") for n in needs]]).encode()).hexdigest()
        log = self.logs / f"{name}.log"
        old = self.state.get(name)
        if old and old["key"] == key and all(p.exists() for p in outputs):
            self.say(f"{name}: done before")
            return log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        if self.dry_run:
            self.state[name] = {"key": key}
            print(f"{name}: {' '.join(f'{k}={v}' for k, v in (env or {}).items())} {' '.join(cmd)}")
            return ""
        free = shutil.disk_usage(self.work).free
        if free < need_bytes + self.reserve:
            raise SystemExit(f"{name}: needs {need_bytes / GIB:.0f} GiB + {self.reserve / GIB:.0f} GiB reserve, only {free / GIB:.0f} GiB free")
        part = {str(p): str(p.with_name("part-" + p.name)) for p in outputs}
        real_cmd = [part.get(c, c) for c in cmd]
        self.say(f"{name}: start")
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            code = subprocess.run(self.nice + real_cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                  env={**os.environ, **(env or {})}).returncode
        if code:
            self.say(f"{name}: FAILED with code {code}, see {log}")
            raise SystemExit(1)
        for p in outputs:
            os.replace(part[str(p)], p)
        self.state[name] = {"key": key, "minutes": round((time.time() - t0) / 60, 1)}
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        os.replace(tmp, self.state_file)
        self.say(f"{name}: ok in {self.state[name]['minutes']} min")
        return log.read_text(encoding="utf-8", errors="replace")


def cmd_run(a: argparse.Namespace) -> None:
    recipe = json.loads(Path(a.recipe).read_text(encoding="utf-8"))
    work, name = Path(a.work).resolve(), recipe["name"]
    if not a.dry_run:
        (work / "logs").mkdir(parents=True, exist_ok=True)
    run = Runner(work, a.reserve_gib, a.dry_run)
    exe = ".exe" if os.name == "nt" else ""

    def tool(t: str) -> str:
        p = Path(a.bin).resolve() / (t + exe)
        if not a.dry_run and not p.exists():
            raise SystemExit(f"{p} does not exist")
        return str(p)

    ref = Path(a.ref).resolve() if a.ref else work / f"{name}-ref.gguf"
    calib, evalt = Path(recipe["calibration_text"]), Path(recipe["eval_text"])
    for p in (calib, evalt):
        if not a.dry_run and not p.exists():
            raise SystemExit(f"{p} does not exist")
    cpu = ["-lm", "mmap", "-t", str(a.threads)] + a.extra
    first = []
    if not a.ref:
        src = Path(recipe["source"])
        size = sum(p.stat().st_size for p in src.glob("*.safetensors")) if src.exists() else 0
        run.step("convert", [sys.executable, str(REPO / "convert_hf_to_gguf.py"), str(src), "--outfile", str(ref)], [ref], [], need_bytes=size)
        first = ["convert"]
    run.step("smoke", [tool("llama-completion"), "-m", str(ref), *cpu, "-p", "The capital of France is", "-no-cnv", "-n", "12", "--temp", "0", "-c", "512"],
             [], first, inputs=[ref])
    imatrix, stats, base = work / "imatrix.gguf", work / "expert-stats.tsv", work / "base.kld"
    chunks, ctx = str(recipe.get("chunks", 32)), str(recipe.get("ctx", 2048))
    run.step("imatrix", [tool("llama-imatrix"), "-m", str(ref), *cpu, "-f", str(calib), "--parse-special", "-c", ctx, "-b", ctx, "-ub", ctx,
                         "--chunks", chunks, "--no-ppl", "--expert-stats", str(stats), "-o", str(imatrix)], [imatrix, stats], ["smoke"], inputs=[calib])
    kld = ["-f", str(evalt), "-c", ctx, "-b", ctx, "-ub", ctx, "--chunks", chunks, "--kl-divergence-base"]
    run.step("kld-base", [tool("llama-perplexity"), "-m", str(ref), *cpu, *kld, str(base)], [base], ["smoke"], inputs=[evalt])

    sizes = None
    if not a.dry_run:
        kv, tensors = read_model(ref)
        sizes = (tensors, expert_count(kv))
        for b in recipe["builds"]:
            gpu, _ = build_size(tensors, sizes[1], b, b["keep"])
            if gpu > recipe["gpu_gib"] * GIB:
                raise SystemExit(f"{b['name']}: {gpu / GIB:.2f} GiB does not fit the {recipe['gpu_gib']} GiB budget, see the plan command")
    score = recipe.get("score", "reap")
    for b in recipe["builds"]:
        keep, label = b["keep"], b["name"]
        pruned, pruned_im = work / f"{name}-E{keep}-{score}.gguf", work / f"imatrix-E{keep}-{score}.gguf"
        out = work / f"{name}-{label}.gguf"
        need = sum(p.stat().st_size for p in part_paths(ref)) if sizes else 0
        run.step(f"prune-E{keep}", [sys.executable, str(Path(__file__).resolve()), "prune", str(stats), str(keep), str(ref), str(pruned), "--score", score,
                                    "--imatrix", str(imatrix), str(pruned_im), "--keep-file", str(work / f"keep-E{keep}-{score}.json")],
                 [pruned, pruned_im], ["imatrix"], need_bytes=need)
        types = [x for p, t in b["types"].items() for x in ("--tensor-type", f"{p}={t.lower()}")]
        size = sum(build_size(sizes[0], sizes[1], b, keep)) if sizes else 0
        run.step(f"quantize-{label}", [tool("llama-quantize"), "--allow-requantize", "--imatrix", str(pruned_im), *types, str(pruned), str(out),
                                       b.get("default_type", "Q8_0"), str(a.threads)], [out], [f"prune-E{keep}"], need_bytes=size,
                 env={"LLAMA_ROCMFPX_TENSOR_SCALE": "1"})
        log = run.step(f"kld-{label}", [tool("llama-perplexity"), "-m", str(out), *cpu, *kld, str(base), "--kl-divergence"], [],
                       ["kld-base", f"quantize-{label}"])
        for line in log.splitlines():
            if line.startswith(("Mean", "Same")):
                run.say(f"{label}: {' '.join(line.split())}")
    if not a.dry_run:
        run.say("all steps done")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("recipe")
    p.add_argument("model", help="GGUF of the full model, or only its header")
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("prune")
    p.add_argument("stats")
    p.add_argument("keep", type=int)
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--score", choices=["reap", "freq", "weight", "contrib"], default="reap")
    p.add_argument("--imatrix", nargs=2, metavar=("IN", "OUT"))
    p.add_argument("--keep-file")
    p.set_defaults(func=cmd_prune)
    p = sub.add_parser("join", help="write separately made parts (backbone, Engram) as one split model")
    p.add_argument("prefix", help="output name without -00001-of-0000N.gguf")
    p.add_argument("parts", nargs="+")
    p.add_argument("--add-template", help="add tokenizer.chat_template from this file if the first part has none")
    p.set_defaults(func=cmd_join)
    p = sub.add_parser("run")
    p.add_argument("recipe")
    p.add_argument("--work", required=True)
    p.add_argument("--bin", required=True, help="folder with the llama.cpp programs")
    p.add_argument("--ref", help="full model as a single GGUF file, skips the conversion")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--reserve-gib", type=float, default=50, help="disk space that must stay free")
    p.add_argument("--dry-run", action="store_true", help="only print the commands")
    p.add_argument("extra", nargs="*", help="after --: extra options for the model runs, for example -- -ngl 20")
    p.set_defaults(func=cmd_run)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
