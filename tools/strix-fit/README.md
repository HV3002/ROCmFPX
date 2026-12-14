# strix-fit: fit large MoE models into Strix Halo GPU memory

Drops the least useful routed experts, quantizes the rest to the ROCmIQ types and measures the result against the full model. This is the recipe behind `DeepSeek-V4.1-Flash-1017 ... IQ1_S_ROCMIQ-E312`.

## Commands

```bash
# sizes of every build, and the most experts that fit the memory budget (a downloaded GGUF header is enough)
python tools/strix-fit/strix_fit.py plan recipe.json model.gguf

# the whole job: convert, imatrix + expert stats, KLD base, prune, quantize, KLD
python tools/strix-fit/strix_fit.py run recipe.json --work /data/job --bin build/bin --threads 32
python tools/strix-fit/strix_fit.py run recipe.json --work /data/job --bin build/bin --dry-run   # only print the commands

# only the pruning
python tools/strix-fit/strix_fit.py prune expert-stats.tsv 312 full.gguf pruned.gguf --score reap --imatrix full.imatrix.gguf pruned.imatrix.gguf
```

`run` writes `logs/status.txt` and one log per step. After a stop, start it again with the same command: finished steps are skipped, and a step runs again when its command, its input files or an earlier step changed. It stops before a step that does not fit on the disk, and before the pruning if a build is larger than `gpu_gib`. It runs at low priority; set `--threads` on shared machines. Options after `--` go to the model runs, for example `-- -ngl 20`.

## Recipe

See `recipes/deepseek-v41-flash.json`.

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

## Limits

- `run` needs the full model as one GGUF file; `prune` also takes split files.
- Separate experts only (`ffn_*_exps`). A per-expert tensor with an unknown name stops the pruning.
- `plan` does not count the `.scale` tensors (150 KB for DeepSeek-V4.1-Flash), the context or compute buffers.

Tests: `python tools/strix-fit/test_strix_fit.py`
