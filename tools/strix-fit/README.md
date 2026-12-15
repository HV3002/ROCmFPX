# strix-fit: fit large MoE models into Strix Halo GPU memory

Drops the least useful routed experts, quantizes the rest to the ROCmIQ types and measures the result against the full model. This is the recipe behind `DeepSeek-V4.1-Flash-1017 ... IQ1_S_ROCMIQ-E312`.

## Commands

```bash
# sizes of every build, and the most experts that fit the memory budget (a downloaded GGUF header is enough)
python tools/strix-fit/strix_fit.py plan recipe.json model.gguf

# the whole job: convert, imatrix + expert stats, KLD base, prune, quantize, KLD
python tools/strix-fit/strix_fit.py run recipe.json --work /data/job --bin build/bin --threads 32
python tools/strix-fit/strix_fit.py run recipe.json --work /data/job --bin build/bin --dry-run   # only print the commands

# separately made parts (for example backbone + Engram table) as one split model
python tools/strix-fit/strix_fit.py join out/Model-E312 backbone-E312.gguf engram-iq4_nl.gguf --add-template chat_template.jinja

# only the pruning
python tools/strix-fit/strix_fit.py prune expert-stats.tsv 312 full.gguf pruned.gguf --score reap --imatrix full.imatrix.gguf pruned.imatrix.gguf
```

`run` writes `logs/status.txt` and one log per step. After a stop, start it again with the same command: finished steps are skipped, and a step runs again when its command, its input files or an earlier step changed. It stops before a step that does not fit on the disk, and before the pruning if a build is larger than `gpu_gib`. It runs at low priority; set `--threads` on shared machines. Options after `--` go to the model runs, for example `-- -ngl 20`.

## Recipe

See `recipes/deepseek-v41-flash.json` (1017) and `recipes/deepseek-v41-flash-1214.json` (1214: the same build plus a
layer-dependent one: 2-bit down projections in the first and last 8 layers, 1.5-bit in the middle, and more experts in
the same memory). The order of `types` matters: the first matching pattern wins, as in `llama-quantize`.

| Key | Meaning |
|---|---|
| `source` | folder with the safetensors files |
| `gpu_gib` | memory budget for the weights; leave room for context and drafter |
| `calibration_text`, `eval_text` | text for the imatrix and for the KLD test; use different texts |
| `score` | expert ranking: `reap` = mean output norm per use, `freq` = number of uses, `weight` = sum of router weights, `contrib` = sum of output norms |
| `builds[].keep` | experts kept per layer |
| `builds[].types` | regex to type, passed to `llama-quantize --tensor-type`; everything else gets `default_type` |
| `builds[].ssd_tensors` | regex list of tensors that stay on the SSD and do not count for `gpu_gib` |

The best score depends on the model. `reap` worked for DeepSeek-V4.1-Flash (312 of 384 experts, 96.4% of the routing weight kept). On Ergo it kept only 42.5% of the routed tokens (100 of 256 experts), against 68.7% for `freq`, and that `reap` build was unusable. Check the "routed share kept" line before quantizing.

## Machines with little disk

DeepSeek-V4.1-Flash needs about 476 GB for the source and 508 GB for the converted model. When both do not fit, convert
in stages and delete as you go (`DSV41_PART` in `conversion/deepseek41.py`):

1. `DSV41_PART=engram convert_hf_to_gguf.py SRC --outtype bf16 --outfile engram.gguf` writes only the Engram table (203 GB).
2. Move the small Engram tensors (gate and kv projections) out of the two Engram shards and delete the shards (203 GB free again).
3. `llama-quantize --allow-requantize --tensor-type per_layer_token_embd=iq4_nl engram.gguf engram-q.gguf Q8_0` (111 GB), delete engram.gguf.
4. `DSV41_PART=backbone convert_hf_to_gguf.py ...` writes everything else (305 GB); then the source can go.
5. Quantize the backbone with all experts, `prune` the quantized file, then `join` it with the Engram part.

Quantize the backbone with an importance matrix that holds only the expert entries: the full one also has entries for the
grouped `attn_output_a` (8 groups of 4096), which the converter stores as one 2D tensor, so `llama-quantize` stops with
"imatrix size 32768 is different from tensor size 4096". Those tensors are Q8_0 and do not use the importance matrix anyway.

The peak stays near 700 GB instead of about 1.2 TB. Pruning after quantizing costs about 20% more quantize time, but
one backbone serves builds with different expert counts.

## Limits

- `run` needs the full model as one GGUF file; `prune` also takes split files; for little disk see above.
- Separate experts only (`ffn_*_exps`). A per-expert tensor with an unknown name stops the pruning.
- `plan` does not count the `.scale` tensors (150 KB for DeepSeek-V4.1-Flash), the context or compute buffers.

Tests: `python tools/strix-fit/test_strix_fit.py`
