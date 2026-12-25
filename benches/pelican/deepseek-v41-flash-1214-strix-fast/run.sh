#!/bin/bash
# run.sh EFFORT SEED...: ask a running llama-server for the pelican page, once per seed.
# Saves the raw reply as EFFORT/pelican-SEED.json. URL overrides the server address.
set -u
URL=${URL:-http://127.0.0.1:8080}
effort=$1; shift
mkdir -p "$effort"
for s in "$@"; do
    curl -s "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d '{
      "messages": [{"role": "user", "content": "Generate a single self-contained HTML file with a 2D animation of a pelican riding a bicycle"}],
      "chat_template_kwargs": {"reasoning_effort": "'"$effort"'"},
      "temperature": 1.0, "top_p": 1.0, "min_p": 0.0, "top_k": 0, "repeat_penalty": 1.0,
      "seed": '"$s"', "max_tokens": 40000 }' > "$effort/pelican-$s.json"
done
