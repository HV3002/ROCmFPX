# Pelican on a bicycle: DeepSeek V4.1 Flash 1214, ROCMIQ_STRIX_FAST

Prompt, with no system prompt: `Generate a single self-contained HTML file with a 2D animation of a pelican riding a bicycle`

None of the 7 runs wrote a page. Each run used all 40,000 tokens for thinking and stopped with `finish_reason: length`, so `content` is empty and there are no HTML files here.

| File | `reasoning_effort` | Seed | Tokens | Decode | Page |
|---|---|---|---|---|---|
| `max/pelican-1.json` | max | 1 | 40,000 | 25.2 tok/s | none |
| `max/pelican-2.json` | max | 2 | 40,000 | 25.2 tok/s | none |
| `max/pelican-3.json` | max | 3 | 40,000 | 25.2 tok/s | none |
| `max/pelican-4.json` | max | 4 | 40,000 | 25.2 tok/s | none |
| `high/pelican-1.json` | high | 1 | 40,000 | 25.1 tok/s | none |
| `low/pelican-1.json` | low | 1 | 40,000 | 25.2 tok/s | none |
| `low/pelican-2.json` | low | 2 | 40,000 | 25.2 tok/s | none |

The JSON files are the raw server replies, not edited. The thinking is in `choices[0].message.reasoning_content` and the speeds are in `timings`. `SHA256SUMS` has the checksums.

The chat template turns `max` into effort 100, `high` into 75 and `low` into 50.

## Setup

- Machine: MINISFORUM MS-S1 MAX, Ryzen AI Max+ 395, Radeon 8060S, 128 GB
- System: Ubuntu, Vulkan (RADV), built in the container `kyuz0/amd-strix-halo-toolboxes:vulkan-radv_20261218T202715`
- ROCmFPX: `8d665d579`, `cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release`
- Date: 23 December 2026 (`max`, `high`) and 25 December 2026 (`low`)

```bash
llama-server -m DeepSeek-V4.1-Flash-1214-StrixHalo-ROCMIQ_STRIX_FAST-00001-of-00002.gguf \
  -ngl 99 -lm dio -lzm on -c 65536 -ub 2048 -b 2048 -np 1 --jinja --port 8080
```

## Run

```bash
./run.sh max 1 2 3 4
./run.sh high 1
./run.sh low 1 2
python3 extract.py max/*.json high/*.json low/*.json
```

`run.sh` sends the request and saves the raw reply. `extract.py` prints a summary and saves the page as `.html`, unchanged, if there is one. The `max` runs used an earlier version of `run.sh` with the same request.

The scripts and this README were written with an AI assistant (Claude Code).
