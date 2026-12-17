# Orion 1.3 — Development preview

**Next-generation on-premise AI assistant.** The successor to Nova, now with a conversation library, adaptive inference and local-first research tools.

This is an **application development preview**, not a new fine-tuned model release. It runs compatible GGUF chat models with llama.cpp. Orion 1.2 remains the stable source version. The original Orion fine-tuned model, private training data and adapter are not distributed.

## What is new

| Feature | 1.3 preview |
| --- | --- |
| Conversations | New, resume, rename, search, and explicitly confirm deletion; stored locally in SQLite |
| Memory | Relevant saved-memory retrieval rather than injecting the full memory list; can be disabled |
| Interface | Conversation sidebar, chat, settings, tools and code-workspace tabs |
| Inference | Auto, Fast, Balanced and Deep token budgets; automatic selection is heuristic |
| Models | Select an installed GGUF, optionally select a compatible projector, and switch on demand |
| Research | Ranked local document excerpts with filename and PDF page; optional locally installed semantic embedding model |
| Web research | Explicit opt-in and `/web <query>`; Wikipedia search by default, optional Brave Search for wider indexed web results |
| Skills | Heuristic routing for common tasks and custom Markdown commands |
| Performance | CPU and RAM usage, model load time, elapsed response time and estimated output token speed |
| Code workspace | Python syntax validation; generated code is never executed automatically |
| Model development | Synthetic starter data, experimental GPU-only LoRA training, manual model evaluation |

## Start on Windows

1. Install Python 3.13 or a compatible Python version and run:

~~~powershell
python -m pip install -r requirements.txt
~~~

2. Extract a suitable [llama.cpp Windows build](https://github.com/ggml-org/llama.cpp/releases) into `llama/`. Ensure `llama/llama-server.exe` exists.
3. Add one or more compatible GGUF chat models to `models/`. For example, a Qwen3.5-4B instruct GGUF.
4. Double-click `start_orion.bat`. Open [http://127.0.0.1:7861](http://127.0.0.1:7861). The engine uses port 8081 and starts when you load a model or send a message.
5. Close the Orion process to stop its managed engine. No unrelated processes are stopped.

The 1.3 app can use your existing, private model files without copying them by configuring `ORION_MODEL_DIR` and `ORION_LLAMA_DIR`. The existing 1.2 model is **not** a newly trained 1.3 model.

### Optional add-ons

~~~powershell
python -m pip install -r requirements_extras.txt
~~~

- Use a compatible vision projector in `models/vision/`, selected in Settings.
- Put Piper voice files in `voice/` or use `ORION_VOICE_DIR`. Speech recognition uses faster-whisper and downloads an English model on first use.
- For local image generation, install stable-diffusion.cpp and a compatible image model in `imagine/` or set `ORION_IMAGE_DIR`.
- To enable semantic retrieval, install sentence-transformers and set `ORION_EMBEDDING_MODEL` to a **local** embedding-model directory. Without it, Orion uses weighted keyword retrieval. No document text is sent to an embedding provider.
- Web research is disabled by default. Enable it in Settings. Wikipedia returns educational search snippets without a key; configure a separately obtained `BRAVE_SEARCH_API_KEY` for broader web search with strict SafeSearch. A key is never added to the repository. Provider quotas and costs may apply; no API is purchased or configured by this project. Orion retrieves search summaries, not entire websites.

## Commands

`/help`, `/clear`, `/remember <fact>`, `/memories`, `/forget <number>` or `/forget all`, `/explain`, `/summarise` / `/summarize`, `/quiz`, `/email`, `/humanise` / `/humanize`, `/research`, `/analyse` / `/analyze`, and `/imagine`.

Web search: `/web <query>` when enabled. Attach documents for local retrieval, spreadsheets for analysis, or images with a compatible vision projector.

## Tests and evaluation

~~~powershell
python -m unittest discover -s tests -v
python run_eval.py --limit 3
~~~

The evaluator runs available local GGUF models against the same neutral prompts and saves responses, elapsed time and an empty manual score column locally. Use `--models <filename> <filename>` for explicit comparison. It does not upload results. Do not compare different model behaviours as if results were formal benchmarks without independent verification.

## Model development

See [training/README.md](training/README.md) for the synthetic dataset generator and experimental LoRA pipeline. No private training data is used, and no model has been trained or uploaded as part of this application preview. A fresh GPU-trained, quality- and privacy-reviewed model is required for a future weight release.

## Privacy and limitations

By default Orion runs on localhost, with unencrypted local chat and memory storage. Saved conversations, documents, generated files and models are excluded from Git. Do not expose the server to the internet. The web-search option sends only the explicitly entered search query to the selected provider; it does not send saved conversations, documents or memories.

Responses can be incorrect. Retrieved passages and search results are treated as untrusted reference data and should be independently checked. Automatic inference modes, skill routing and token-speed estimates are heuristic. The code workspace validates syntax only. The optional third-party add-ons, real semantic model and live web-search APIs require additional integration testing.

## Licence

MIT for Orion application source; Qwen3.5-4B and third-party models, engines and dependencies retain their own licences. See [LICENSE](LICENSE).

**Orion — making on-premise AI easy to use.**
