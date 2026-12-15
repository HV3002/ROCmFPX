#!/usr/bin/env python3
"""python tools/strix-fit/test_strix_fit.py (needs no model and no llama.cpp build)"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strix_fit as sf  # noqa: E402
from strix_fit import GGMLQuantizationType as Q, gguf  # noqa: E402

N_EXPERT, N_EMBD, N_FF = 6, 256, 512
rng = np.random.default_rng(0)


def write_model(path: Path, extra: dict | None = None) -> dict:
    w = gguf.GGUFWriter(path, "deepseek41")
    w.add_expert_count(N_EXPERT)
    w.add_array("test.list", ["a", "b"])
    data = {"token_embd.weight": rng.normal(size=(32, N_EMBD))}
    for il in range(2):
        data |= {f"blk.{il}.ffn_norm.weight": rng.normal(size=N_EMBD),
                 f"blk.{il}.ffn_gate_inp.weight": rng.normal(size=(N_EXPERT, N_EMBD)),
                 f"blk.{il}.exp_probs_b.bias": rng.normal(size=N_EXPERT),
                 f"blk.{il}.exp_probs_b_vl.bias": rng.normal(size=N_EXPERT),
                 f"blk.{il}.ffn_up_exps.weight": rng.normal(size=(N_EXPERT, N_FF, N_EMBD)),
                 f"blk.{il}.ffn_down_exps.weight": rng.normal(size=(N_EXPERT, N_EMBD, N_FF)),
                 f"blk.{il}.ffn_up_shexp.weight": rng.normal(size=(N_FF, N_EMBD))}
    data |= extra or {}
    data = {k: v.astype(np.float32) for k, v in data.items()}
    for k, v in data.items():
        w.add_tensor(k, v)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return data


def write_stats(path: Path) -> None:
    # expert 5 is rare but strong, expert 0 is never routed
    count = [0, 50, 40, 30, 20, 1]
    sum_gn = [0, 5, 40, 3, 60, 9]
    rows = [f"{il}\t{e}\t100\t{count[e]}\t{count[e]}\t{sum_gn[e]}\t1" for il in range(2) for e in range(N_EXPERT)]
    path.write_text("layer\texpert\ttokens\tcount\tsum_g\tsum_gn\tsum_n\n" + "\n".join(rows) + "\n")


class StrixFit(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_scores(self):
        write_stats(self.dir / "s.tsv")
        self.assertEqual(sf.choose_experts(self.dir / "s.tsv", 3, "freq")[0][0], [1, 2, 3])
        self.assertEqual(sf.choose_experts(self.dir / "s.tsv", 3, "reap")[0][0], [2, 4, 5])
        self.assertEqual(sf.choose_experts(self.dir / "s.tsv", 3, "contrib")[0][0], [2, 4, 5])
        with self.assertRaises(SystemExit):
            sf.choose_experts(self.dir / "s.tsv", 7, "freq")

    def test_prune(self):
        write_stats(self.dir / "s.tsv")
        data = write_model(self.dir / "m.gguf")
        sf.prune(self.dir / "s.tsv", 3, "reap", self.dir / "m.gguf", self.dir / "p.gguf", None, None)
        r = gguf.GGUFReader(self.dir / "p.gguf")
        self.assertEqual(r.fields["deepseek41.expert_count"].contents(), 3)
        self.assertEqual(r.fields["test.list"].contents(), ["a", "b"])
        self.assertEqual([t.name for t in r.tensors], list(data))
        for t in r.tensors:
            want = data[t.name][[2, 4, 5]] if sf.EXPERT_RE.match(t.name) else data[t.name]
            np.testing.assert_array_equal(np.asarray(t.data).reshape(want.shape), want, t.name)
        del r

    def test_unknown_expert_tensor_stops(self):
        write_stats(self.dir / "s.tsv")
        write_model(self.dir / "m.gguf", {"blk.0.exp_new_thing.weight": np.zeros((N_EXPERT, 4))})
        with self.assertRaisesRegex(SystemExit, "looks like a per-expert tensor"):
            sf.prune(self.dir / "s.tsv", 3, "reap", self.dir / "m.gguf", self.dir / "p.gguf", None, None)

    def test_plan(self):
        write_model(self.dir / "m.gguf")
        kv, tensors = sf.read_model(self.dir / "m.gguf")
        build = {"types": {"_exps": "ROCMIQ1_S", "token_embd": "IQ4_NL"}, "ssd_tensors": ["token_embd"]}
        gpu, ssd = sf.build_size(tensors, sf.expert_count(kv), build, 3)
        experts = 2 * 2 * 3 * N_EMBD * N_FF // 256 * 50
        f32 = 2 * 4 * (N_EMBD + 3 * N_EMBD + 3 + 3)
        self.assertEqual(gpu, experts + f32 + sf.tensor_bytes((N_EMBD, N_FF), Q.Q8_0) * 2)
        self.assertEqual(ssd, sf.tensor_bytes((N_EMBD, 32), Q.IQ4_NL))
        self.assertEqual(sf.most_experts(tensors, N_EXPERT, build, gpu), 3)
        self.assertEqual(sf.most_experts(tensors, N_EXPERT, build, gpu - 1), 2)

    def test_join(self):
        data = write_model(self.dir / "b.gguf")
        w = gguf.GGUFWriter(self.dir / "e.gguf", "deepseek41")
        w.add_expert_count(N_EXPERT)
        table = rng.normal(size=(64, N_EMBD)).astype(np.float32)
        w.add_tensor("per_layer_token_embd.weight", table)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        (self.dir / "t.jinja").write_text("{{ x }}")
        out = sf.join([self.dir / "b.gguf", self.dir / "e.gguf"], str(self.dir / "m"), self.dir / "t.jinja")
        self.assertEqual([p.name for p in out], ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"])
        r1, r2 = gguf.GGUFReader(out[0]), gguf.GGUFReader(out[1])
        for i, r in enumerate((r1, r2)):
            self.assertEqual(r.fields["split.no"].contents(), i)
            self.assertEqual(r.fields["split.count"].contents(), 2)
            self.assertEqual(r.fields["split.tensors.count"].contents(), len(data) + 1)
            self.assertEqual(r.fields["deepseek41.expert_count"].contents(), N_EXPERT)
        self.assertEqual(r1.fields["tokenizer.chat_template"].contents(), "{{ x }}")
        self.assertNotIn("tokenizer.chat_template", r2.fields)
        np.testing.assert_array_equal(np.asarray(r2.tensors[0].data).reshape(table.shape), table)
        for t in r1.tensors:
            np.testing.assert_array_equal(np.asarray(t.data).reshape(data[t.name].shape), data[t.name], t.name)
        del r1, r2
        # joining again (parts that already carry split keys) gives the same keys
        out2 = sf.join(out, str(self.dir / "n"), None)
        r = gguf.GGUFReader(out2[1])
        self.assertEqual(r.fields["split.no"].contents(), 1)
        del r

    def test_restart(self):
        (self.dir / "logs").mkdir()
        runs, out, done = self.dir / "runs", self.dir / "out", self.dir / "done"
        code = "import sys; open(sys.argv[1], 'a').write('x'); open(sys.argv[2], 'w').write('x'); sys.exit(int(sys.argv[3]))"

        def go(fail, arg="a"):
            r = sf.Runner(self.dir, 0, False)
            r.step("one", [sys.executable, "-c", code, str(runs), str(out), "0", arg], [out], [])
            r.step("two", [sys.executable, "-c", code, str(runs), str(done), str(fail)], [done], ["one"])

        with self.assertRaises(SystemExit):
            go(1)
        self.assertFalse(done.exists())  # a failed step leaves no finished file
        go(0)
        self.assertEqual(runs.read_text(), "xxx")  # one, two (failed), two again
        go(0)
        self.assertEqual(runs.read_text(), "xxx")
        go(0, "b")  # a changed command runs again, and so does the step after it
        self.assertEqual(runs.read_text(), "xxxxx")


if __name__ == "__main__":
    unittest.main()
