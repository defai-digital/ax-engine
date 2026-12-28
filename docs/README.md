# AX Engine documentation

[Getting started](GETTING-STARTED.md) walks through installing AX Engine on
Apple Silicon, loading a model, and sending a chat request. If a server is
already running, point your client at `http://127.0.0.1:31418/v1` and use the
model ID from `GET /v1/models`. [API compatibility](API-COMPATIBILITY.md)

## Install and run

| Task | Guide |
| --- | --- |
| Download a model and chat in the desktop app | [macOS app](MACOS-APP.md) · [Updates](MACOS-UPDATES.md) · [Privacy](MACOS-PRIVACY.md) |
| Run a local server from Terminal | [Installation](GETTING-STARTED.md#installation) · [CLI commands](CLI.md) · [Ports](PORTS.md) |
| Choose a pack for your hardware | [Supported models](SUPPORTED-MODELS.md) · [Memory usage](MEMORY-USAGE.md) · [FAQ](FAQ.md) |
| Check a downloaded release | [Release verification](RELEASING.md#standalone-verification-from-v830) |

## Connect a client

| Task | Guide |
| --- | --- |
| Send chat requests, stream output, or use tools | [Server](SERVER.md) · [API compatibility](API-COMPATIBILITY.md) · [OpenClaw](OPENCLAW.md) |
| Integrate from an application | [Language SDKs](sdk/README.md) · [In-process and HTTP clients](LOCAL-ENGINE-CLIENTS.md) |
| Serve more than one model | [Load, route, and unload models](SERVER.md#multi-model-serving) |
| Generate embeddings | [Embedding models and API](EMBEDDINGS.md) |
| Connect over a local network | [Ports and binding](PORTS.md) · [LAN discovery](LAN-DISCOVERY.md) |
| Run Linux CUDA inference or route a fleet | [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang#quick-start) · [AX Serving](AX-SERVING.md) |

## Model formats and qualification

The default Qwen 3.8 selectors choose pinned AXQ MXFP4 packs with MTP
sidecars. Running model MTP requires explicit opt-in. The 27B MXFP8 pack is
a catalog Candidate. Flash Next MXFP8 is a local preview. [Qwen 3.8 format policy](QWEN38-FORMAT-POLICY.md)

- `qwen3.8-27b:axq` is the primary optimization target. Its record tracks checkpoint health and open MTP gates. [27B qualification](model-certifications/qwen3.8-27b-axq.md)
- `qwen3.8-flash-next:axq` — Second SKU. Qualification and certification standard: MacBook Pro M5 Max 128 GB, single-stream resident (one request at a time, MTP off, contexts up to 32k). MXFP4 MTP target. The signed v7.9.0 release passed the direct-default gates on this standard. AX certification record: Candidate. Model MTP remains an experimental opt-in; MTP Tier 2 is pending. [Flash Next qualification](model-certifications/qwen3.8-flash-next.md)

For accelerated generation, see [MTP](mtp/README.md) or
[DFlash2 drafter setup](mtp/README.md#dflash2). For promotion criteria and
end-of-life decisions, see the [model support policy](MODEL-SUPPORT-POLICY.md).

## Measure performance

| Task | Guide |
| --- | --- |
| Compare Qwen 3.8 on M5 Max | [Tables and charts](../README.md#performance) · [Workload and raw results](../benchmarks/results/qwen38-m5-modes-20261125/README.md) |
| Find measurements for a particular workload or hardware tier | [Performance index](performance/README.md) · [Dated results](PERFORMANCE-RESULTS.md) |
| Interpret throughput and first-text latency | [Performance](PERFORMANCE.md) · [Chat performance](CHAT-PERFORMANCE.md) |
| Reproduce runtime or serving tests | [Benchmarks](BENCHMARKS.md) · [Serving benchmarks](SERVING-BENCHMARKS.md) · [Benchmark design](BENCH-DESIGN.md) |

## Develop and operate the runtime

- [Architecture](ARCHITECTURE.md) and [MLX backend](MLX-BACKEND.md) describe model execution and crate boundaries.
- [Scheduler](SCHEDULER.md), [KV cache](KV-CACHE.md), and [long context](LONG-CONTEXT.md) cover batching, prefix reuse, and memory pressure.
- [Source builds](GETTING-STARTED.md#source), [testing](TESTING.md), and [serving invariants](SERVING-INVARIANTS.md) cover development and verification.
- [Releasing](RELEASING.md) and [release notes](releases/README.md) cover distribution.
