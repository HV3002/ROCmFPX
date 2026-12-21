# Strix Halo low-bit pair: ROCMIQ_STRIX_FAST and ROCMIQ_STRIX

Two `llama-quantize` presets for MoE models on a 128 GB Strix Halo (8060S, gfx1151).
Both keep the same low-bit routed experts, so both fit the same machine; they differ
in what every token has to read.

| Tensor | ROCMIQ_STRIX_FAST | ROCMIQ_STRIX |
|---|---|---|
| routed gate / up experts | ROCmIQ1_S (ROCmIQ2_XXS for up when there is no gate) | same |
| routed down experts | ROCmIQ2_XXS | ROCmIQ2_XXS |
| router (`ffn_gate_inp`) | F16 | F16 |
| attention, shared experts, dense FFN | Q4_K | Q5_K |
| attention K / V | Q5_K | Q6_K |
| tensors under 1M weights, latent / attention-gate / MTP projections | Q8_0 | Q8_0 |
| output head | Q4_K | Q6_K |
| `token_embd` | Q6_K | Q8_0 |
| per-layer embedding tables | IQ4_NL | IQ4_NL |

A model without routed experts gets ROCmIQ2_XXS FFNs. Both presets need an imatrix.
Tensor overrides (`--tensor-type`) still win over the preset.

## Why these choices (8060S, AMD Vulkan driver, profiles in `profiles/`)

Decode is bound by the bytes read per token. A token reads every dense tensor but only
the routed experts it picks, so on DeepSeek V4.1 Flash (E312 file) the dense part is
two thirds of the time:

| Part | ms per token |
|---|---|
| attention | 17.6 |
| routed experts | 10.1 |
| shared experts | 5.0 |
| output head | 2.6 |
| F32 router | 1.4 |
| ~64 small ops per layer | 7.2 |

Measured read speed per format (big mat-vec shapes, GB/s): Q8_0 212, Q5_K 203, Q4_K 198,
ROCmFP4 191, ROCmIQ1_S experts 179, ROCmIQ2_XXS experts 175.

- **Q4_K for the dense part in FAST**: same 4.5 bits as ROCmFP4 but 4% faster on dense
  mat-vec (ROCmFP4 decodes through a table; a table-free decode was tried and was slower).
- **F16 router in both**: the F32 router costs 1.4 ms per token on DeepSeek V4 for no
  quality gain.
- **Experts unchanged between the two**: they hold most of the memory; changing them
  would change which machines the model fits.

## Predicted decode speed, DeepSeek V4.1 Flash 1214 E312

`strix_cost.py --small-ops 64 --profile profiles/8060s-vulkan-dev.json` with `--swap`:

| Build | ms per token | tok/s |
|---|---|---|
| published file (Q5_K dense, F32 router) | 45.8 | 21.9 (real: 22.9) |
| ROCMIQ_STRIX | 45.1 | 22.2 |
| ROCMIQ_STRIX_FAST | 40.2 | 24.9 |
| same, ROCmFP4 instead of Q4_K | 43.4 | 23.1 |

The tool reads about 5% low against real runs. A community test of a file like FAST
(Q4_K dense + F16 router) measured 25.4 tok/s at KLD 0.025.

## Still open

- Quality of FAST vs STRIX on the same source (KLD against the full model).
- The ~64 small ops per layer cost 7 ms per token on DeepSeek V4; fusing them is the
  biggest kernel-side gain left (40 per layer would give about +1.3 tok/s).
- The ROCmFP4 dense kernel is ~4% behind Q4_0; fixing that would let FAST use ROCmFP4.
