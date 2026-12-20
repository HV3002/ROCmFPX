# Strix tune bed

Speed decisions for this fork (kernels, formats, recipes, drafter settings) are made for Strix Halo
(Radeon 8060S, gfx1151, 128 GB unified memory, about 215-230 GB/s) and nothing else. A CPU or CUDA
server shows other trade-offs, so its timings must not steer them. The tune bed carries the Strix
numbers to any machine:

| Part | Runs on | What it does |
|---|---|---|
| `profile.py` | the Strix machine | times every weight type at real model shapes (decode, synthetic weights, no download) and writes `profiles/*.json` with the driver, power mode and build |
| `strix_cost.py` | anywhere | reads a GGUF header (file or URL), prices every weight read per token with the profile, prints ms/token, tok/s and where the time goes; `--swap` tries recipe changes |
| `cluster/check.sh` | the cluster | builds the Vulkan backend and runs the correctness tests on the CPU Vulkan driver (lavapipe), and compile-checks the HIP backend for gfx1151 |

## Rules

- Speed comes from a Strix profile or a run on the Strix machine. Cluster runs give quality only
  (PPL, KLD, drafter acceptance as maths) and every such number is labelled CPU.
- A new or changed kernel or format needs a Vulkan vs CPU check on the Strix machine
  (`test-backend-ops -b Vulkan0`) and a HIP kernel before it is called a Strix format.
- Re-profile after any kernel change and after driver updates; keep the old profile to compare.

## Use

On the Strix machine (Vulkan build with the STRIX perf cases in `test-backend-ops`):

```
python tools/strix-bed/profile.py --bin build-vk/bin/test-backend-ops --label "what changed" \
    --out tools/strix-bed/profiles/8060s-vulkan.json
```

Anywhere:

```
python tools/strix-bed/strix_cost.py model-00001-of-00002.gguf --shard model-00002-of-00002.gguf \
    --profile tools/strix-bed/profiles/8060s-vulkan.json
python tools/strix-bed/strix_cost.py model.gguf --swap 'attn_.*=q4_0_rocmfp4_fast' --swap 'ffn_down_exps=rocmiq1_s'
```

The estimate covers weight reads plus a fixed cost per small op. It leaves out attention over the
KV cache, so long contexts run slower than it says. Check it against one real Strix run per model.
