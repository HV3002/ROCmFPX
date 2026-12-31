# llama-omni-cli

Speech, picture and text tool for MiniCPM-o 5.5. It listens to recorded questions and saves a spoken answer.

Ported from [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni) at `de250a94f` (MIT, see [LICENSE](LICENSE)). Changes here: Windows support and `--lang en|zh`. The sample pictures and sounds of the original are not included.

## Use

Keep the folders `audio`, `tts`, `vision` and `token2wav-gguf` next to the model file. Record 16 kHz mono WAV files:

- `q_0000.wav`: any short clip, it is only used to start up
- `q_0001.wav`: your question
- `q_0001.jpg`: a picture for it (optional, then add `--omni`)

```bash
cmake -B build -DGGML_VULKAN=ON
cmake --build build -j --target llama-omni-cli
build/bin/llama-omni-cli -m MiniCPM-o-5_5-IQ2_XXS_ROCMIQ.gguf -ngl 99 --lang en --test q_ 2
```

Run it from the root of the repository, it reads the default voice from `tools/omni/assets`. The answer is saved in pieces in `tools/omni/output/round_000/tts_wav`.

For text and pictures only, use `llama-server` with the mmproj file.
