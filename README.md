<div align="center">

<img src="docs/images/ax-engine-banner.svg" alt="" width="100%">

# AX Engine

[![CI](https://img.shields.io/github/actions/workflow/status/defai-digital/ax-engine/ci.yml?branch=main&label=CI)](https://github.com/defai-digital/ax-engine/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ax-engine?label=PyPI)](https://pypi.org/project/ax-engine/)
[![macOS](https://img.shields.io/badge/macOS-arm64-000000?logo=apple&logoColor=white)](#install-ax-engine-for-macos)
[![MLX](https://img.shields.io/badge/MLX-000000?logo=apple&logoColor=white)](docs/MLX-BACKEND.md)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

</div>

Run language, embedding, and supported vision and speech models locally
on Apple Silicon with MLX. Choose how you want to start.

| If you want to | Start here |
| --- | --- |
| Chat or serve models from a desktop app | [Install the macOS app](#install-ax-engine-for-macos) |
| Serve models from Terminal or connect an OpenAI-compatible client | [Run the CLI server](#run-the-cli-server) |
| Run inference inside Python or Rust | [SDK setup and examples](docs/sdk/README.md) |

[Choose a model](#models) · [Performance](#performance) · [Documentation](docs/README.md)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/ax-engine-macos-catalog.png">
  <img src="docs/images/ax-engine-macos-preview.gif" width="620" alt="AX Engine for macOS mockups with sample data showing Home, Models, Playground, Compare, API and Logs, System, and Settings.">
</picture>

## Install AX Engine for macOS

The prebuilt app requires **Apple Silicon and macOS 26.2 or later**.
AX Engine 8.x targets M5 and later, supports M3 and M4, and runs on M2
on a best-effort basis.

**Starting with AX Engine 9.0.0**, official GPU support and tuning focus on
**M5 and later**. On M1–M4, the app shows a dismissible notice and lets
you continue. Performance and model compatibility may vary. The primary
27B test machine is **Mac Mini M5 Pro 64G RAM**.

The [9.0 roadmap](docs/ROADMAP.md#ax-engine-900) prioritizes Qwen 3.8 27B
AXQ MXFP4 with AX Tendem, followed by DFlash2 MLX. It tracks serving
capabilities against AX Engine for SGLang.

1. Quit AX Engine if it is open. Run the installer in Terminal.

   ```bash
   curl -fsSL https://download.automatosx.com/ax-engine-desktop/install | bash
   ```

2. Open **AX Engine** from Applications. Under **Models → Catalog**, download a
   model that fits your Mac. For 16 GB of unified memory, start with Qwen 3.5
   9B 4-bit and a short context.
3. Select the downloaded model on **Home**, choose **Start Server**, then open
   **Playground** and send a message.

The installer verifies the signed release and installs the app with its
runtime. For a shell command on your PATH, use a CLI installation below.

### Update or verify the app

Choose **AX Engine → Check for Updates…** in version 8.1.0 or later. To verify
a download without installing it, pass `--verify-only` to the installer.
[Installer options](docs/GETTING-STARTED.md#install-the-macos-app) · [Updates](docs/MACOS-UPDATES.md)

## Run the CLI server

With Homebrew, run these commands in one terminal. The first launch downloads
the pinned 27B pack (about 17.4 GB). Allow about 20 GB of free disk and use a
Mac with at least 32 GB of unified memory for this example.

```bash
brew install defai-digital/tap/ax-engine
ax-engine doctor
ax-engine serve qwen3.8-27b:axq
```

Leave the server running. In a **second terminal**, list the loaded models and
send a chat request. For a different model, use the ID returned by
`/v1/models`. The reply text appears in `choices[0].message.content`.

```bash
curl -fsS http://127.0.0.1:31418/v1/models

curl -fsS http://127.0.0.1:31418/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64}'
```

For a CLI without Homebrew, use the [standalone download](docs/GETTING-STARTED.md#standalone-download-no-homebrew).
For in-process Python inference, run `python -m pip install "ax-engine>=8.1.0,<9"`
in a Python 3.12+ virtual environment. [Python installation](docs/GETTING-STARTED.md#python-wheel-sdk-no-homebrew-needed) · [SDK examples](docs/sdk/README.md)

## Models

| Use | Model selector | Operating guidance |
| --- | --- | --- |
| Compact chat | `qwen3.5-9b` | Community 4-bit pack for a single model and short contexts on a 16 GB Mac. |
| General chat | `qwen3.8-27b:axq` | Pinned AXQ MXFP4 MTP pack, 32 GB+ recommended. |
| Large-memory chat | `qwen3.8-flash-next:axq` | Flash Next MXFP4. The standard profile runs one resident request on M5 Max 128 GB, with up to 32,768 tokens across input and output. |
| Coding | `tiel-coder-35b:axq` | Tiel Coder 35B-A3B development pack. |

Run `ax-engine download --list` to see the catalog in your installed version.
For embeddings, images, audio, video, and OCR, check the inputs and endpoints
supported by the specific checkpoint. [Supported models](docs/SUPPORTED-MODELS.md) · [Embeddings](docs/EMBEDDINGS.md) · [API compatibility](docs/API-COMPATIBILITY.md)

**Qwen 3.8 27B.** Primary optimization target. Checkpoint Tier 1. MTP Tier 2 pending. AX certification record: Candidate (gates open).
The default alias selects [AutomatosX/AX-Qwen3.8-27B-MLX-AXQ-MXFP4-MTP at `b2c5354f779e430d0c1733143db848a72b71c16e`](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-MLX-AXQ-MXFP4-MTP/tree/b2c5354f779e430d0c1733143db848a72b71c16e).
[27B qualification record](docs/model-certifications/qwen3.8-27b-axq.md)

**Qwen 3.8 Flash Next.** Second SKU. Qualification and certification standard: MacBook Pro M5 Max 128 GB, single-stream resident (one request at a time, MTP off, contexts up to 32k). MXFP4 MTP target. The signed v7.9.0 release passed the direct-default gates on this standard. AX certification record: Candidate. Model MTP remains an experimental opt-in; MTP Tier 2 is pending.
[Flash Next qualification record](docs/model-certifications/qwen3.8-flash-next.md) · [Formats and selectors](docs/QWEN38-FORMAT-POLICY.md)

## Performance

### MacBook Pro M5 Max 128 GB

The measurements below use pinned AXQ MXFP4 packs on one MacBook Pro
with one active streaming request. The decode workload uses code, math
and prose prompts with a 64-token output cap.

- **Qwen 3.8 27B.** AX Engine measured 35.46 output tok/s in direct
  greedy mode and 113.40 with DFlash2. Splash measured 108.93 with the
  same drafter on this workload. DFlash2 needs a matching local drafter
  and eligible greedy text. [DFlash2 setup](docs/mtp/README.md#dflash2)
- **Qwen 3.8 Flash Next.** Direct decode rates were close at 59.74 tok/s
  for AX Engine and 59.60 for oMLX. First-text latency depends on the input
  length and is reported separately.

Decode measures output after the first streamed text chunk. Effective
prefill estimates the input-token rate from the difference between two
first-text probes, so it can move differently from absolute first-text
latency. A dash means the configuration did not produce that metric.
[Workload, route checks and reproduction](benchmarks/results/qwen38-m5-modes-20261125/README.md) · [Draft-tree calibration](docs/DFLASH2-TREE-VERIFY.md#train-a-branch-probability-calibrator)

<!-- qwen38-m5-modes:begin -->

#### Qwen 3.8 Flash Next MXFP4

![Qwen 3.8 Flash Next decode and effective prefill by engine version and mode on M5 Max.](docs/assets/perf-qwen38-flash-next-m5-modes.svg)

| Engine and mode | Decode (output tok/s) | Effective prefill (input tok/s) | First text, 127–128 input tokens (s) | First text, 1,492 input tokens (s) | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| oMLX 0.8.2 (Direct greedy) † | 59.60 | 4,061.45 | 0.36 | 0.70 | Measured |
| mlx-lm 0.32.0 (Direct greedy) | — | — | — | — | Pack unsupported |
| MTPLX 2.12.3 (Direct greedy) | — | — | — | — | Startup failed |
| TensorFold 1.3.4 (Direct greedy) | — | — | — | — | Pack unsupported |
| ds4 19b3f501 (Direct greedy) | — | — | — | — | Pack unsupported |
| Splash 1.7.0 (DFlash2) | — | — | — | — | Pack unsupported |
| AX Engine 8.1.0+02ab4a08 (Direct greedy) † | 59.74 | 2,841.18 | 0.21 | 0.69 | Measured |

† Median of three runs interleaved with the neighbouring † rows, with 150 seconds of rest before each run, in one later session on the same day; the other rows are single runs from the original session. See the [campaign notes](benchmarks/results/qwen38-m5-modes-20261125/README.md#paired-rerun).

<details>
<summary>Flash Next first-text latency by input length</summary>

**First text by input length**, one cold direct greedy request. The servers ran one after another in the order AX Engine, oMLX, AX Engine, with 150 seconds of rest before each; the AX Engine column is the mean of its two runs. Lower is better. [Measurements and method](docs/performance/flash-next-moe-gather-tiles-2026-11-26.md).

![Qwen 3.8 Flash Next cold first text by input length on M5 Max.](docs/assets/perf-qwen38-flash-next-m5-first-text-by-length.svg)

| Input tokens | AX Engine 8.1.0+8108ac93 (s) | oMLX 0.8.2 (s) | AX Engine against oMLX |
| ---: | ---: | ---: | ---: |
| 36 | 0.168 | 0.165 | +2% |
| 127 | 0.189 | 0.350 | −46% |
| 231 | 0.219 | 0.232 | −6% |
| 413 | 0.285 | 0.291 | −2% |
| 803 | 0.416 | 0.432 | −4% |
| 1,492 | 0.642 | 0.692 | −7% |
| 2,233 | 1.046 | 1.327 | −21% |
| 2,961 | 1.350 | 1.421 | −5% |
| 4,443 | 2.102 | 2.170 | −3% |
| 6,523 | 3.087 | 3.191 | −3% |
| 9,123 | 4.405 | 4.522 | −3% |
| 13,023 | 6.352 | 6.441 | −1% |

</details>

#### Qwen 3.8 27B MXFP4

![Qwen 3.8 27B decode and effective prefill by engine version and mode on M5 Max.](docs/assets/perf-qwen38-27b-m5-modes.svg)

| Engine and mode | Decode (output tok/s) | Effective prefill (input tok/s) | First text, 127–128 input tokens (s) | First text, 1,492 input tokens (s) | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Splash 1.7.0 (DFlash2) † | 108.93 | 1,323.63 | 0.17 | 1.20 | Measured |
| oMLX 0.8.2 (Direct greedy) † | 34.68 | 1,060.18 | 0.22 | 1.51 | Measured |
| oMLX 0.8.2 (DFlash2) | 40.02 | 1,027.14 | 0.30 | 1.65 | Measured |
| mlx-lm 0.32.0 (Direct greedy) | 31.92 | 857.92 | 0.24 | 1.83 | Measured |
| MTPLX 2.12.3 (Direct greedy) | 31.18 | 800.05 | 0.24 | 1.94 | Measured |
| TensorFold 1.3.4 (Direct greedy) | — | — | — | — | Pack unsupported |
| TensorFold 1.3.4 (DFlash2) | — | — | — | — | Pack unsupported |
| ds4 19b3f501 (Direct greedy) | — | — | — | — | Pack unsupported |
| AX Engine 8.1.0+02ab4a08 (Direct greedy) † | 35.46 | 1,028.41 | 0.16 | 1.49 | Measured |
| AX Engine 8.1.0+02ab4a08 (DFlash2) † | 113.40 | 1,023.89 | 0.16 | 1.49 | Measured |

† Median of three runs interleaved with the neighbouring † rows, with 150 seconds of rest before each run, in one later session on the same day; the other rows are single runs from the original session. See the [campaign notes](benchmarks/results/qwen38-m5-modes-20261125/README.md#paired-rerun).

<!-- qwen38-m5-modes:end -->

For measurements at other output lengths, after idle time, or with concurrent
requests, see the [performance guide](docs/performance/README.md) and
[Qwen 3.8 runtime controls](docs/PERFORMANCE-RESULTS.md#qwen-38-mxfp4-evidence).

## Components and workflow

![HTTP and in-process callers enter the session layer. For a native generation step, AX admits runnable work, plans a decode-first batch, executes it with MLX, and emits output deltas.](docs/images/ax-engine-components.svg)

HTTP clients connect to `ax-engine-server`; Rust and Python hosts can
embed the session API. Each native model served over HTTP keeps its own
session and scheduler. The core chooses a route-compatible batch, MLX
executes the step, and the engine returns output deltas. HTTP streaming
sends those deltas as SSE chunks, which can contain multiple tokens.
[Architecture](docs/ARCHITECTURE.md) · [SDKs](docs/sdk/README.md) · [Multi-model serving](docs/SERVER.md#multi-model-serving) · [Scheduler](docs/SCHEDULER.md) · [KV cache](docs/KV-CACHE.md)

## Documentation

| Task | Guide |
| --- | --- |
| Install or troubleshoot | [Getting started](docs/GETTING-STARTED.md) · [macOS app](docs/MACOS-APP.md) · [FAQ](docs/FAQ.md) |
| Connect a client or agent | [Server](docs/SERVER.md) · [API compatibility](docs/API-COMPATIBILITY.md) · [SDKs](docs/sdk/README.md) · [OpenClaw](docs/OPENCLAW.md) |
| Build or test AX Engine | [Source build](docs/GETTING-STARTED.md#source) · [Testing](docs/TESTING.md) · [Contributing](CONTRIBUTING.md) |
| Explore other topics | [Documentation index](docs/README.md) |

## Related projects

- [AX Quant](https://github.com/defai-digital/ax-quant) — Quantizes model checkpoints and builds AXQ packs.
- [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang) — Runs CUDA inference and speculative verification through SGLang.
- [AX Tendem](https://github.com/defai-digital/ax-tendem) — Develops speculative draft models and integrations for MLX and SGLang.
- [AX Serving](docs/AX-SERVING.md) — Routes requests and orchestrates inference fleets.

## Contributing

Issues, wishlist items, reproducible benchmarks, and docs feedback are welcome.
Unsolicited code PRs for runtime, kernel, scheduler, or performance paths are
generally not accepted — open an issue first. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Community

- Website: [automatosx.com](https://automatosx.com)
- Discord: [Join us](https://discord.gg/MECsKdA6zF)
- Email: [enquiry@defai.digital](mailto:enquiry@defai.digital)

## Acknowledgments

AX Engine is grateful to the open-source foundations, benchmarking peers, and
community contributors listed in [Acknowledgments](docs/ACKNOWLEDGMENTS.md).

## License

Apache License, Version 2.0. See [LICENSE](LICENSE).

Copyright (c) 2026 [DEFAI Private Limited](https://defai.digital)
