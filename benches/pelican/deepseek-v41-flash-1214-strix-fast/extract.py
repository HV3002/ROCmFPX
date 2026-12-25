#!/usr/bin/env python3
"""extract.py FILE...: print a summary of each raw reply, and write the page in it (if any) next to it as .html, unchanged."""
import json
import re
import sys

for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as f:
        reply = json.load(f)
    choice, t = reply["choices"][0], reply["timings"]
    text = choice["message"].get("content") or ""
    thinking = choice["message"].get("reasoning_content") or ""
    block = re.search(r"```html[^\n]*\n(.*?)(?:```|\Z)", text, re.S)
    page = block[1] if block else text if "<html" in text.lower() else ""
    if page:
        with open(re.sub(r"\.json$", "", path) + ".html", "w", encoding="utf-8", newline="") as f:
            f.write(page)
    print(f"{path}: {choice['finish_reason']}, {t['predicted_n']} tokens, {t['predicted_per_second']:.1f} tok/s, "
          f"{len(thinking)} characters of thinking, {len(page)} characters of HTML")
