# Getting Started

AX Engine runs models locally on Apple Silicon. Prebuilt packages require
macOS 26.2 or later. From version 9.0.0, AX Engine officially supports and
tunes for M5 and later GPUs. M1–M4 users can dismiss the optimization
notice and continue using the app.

## Installation

| What do you want to do? | Install |
| --- | --- |
| Chat or start a server from the desktop | [macOS app](#install-the-macos-app) |
| Serve models from Terminal | [Homebrew](#homebrew) or [standalone archive](#standalone-download-no-homebrew) |
| Run inference in a Python process | [Python wheel](#python-wheel-sdk-no-homebrew-needed) |
| Build the runtime or extension | [Source](#source) |
| Connect to a server that is already running | Use its [HTTP API](API-COMPATIBILITY.md) or a [client SDK](sdk/README.md). |

### Install the macOS app

Quit AX Engine if it is running, then run the installer in Terminal.

```bash
curl -fsSL https://download.automatosx.com/ax-engine-desktop/install | bash
```

Open **AX Engine** from Applications. In **Models → Catalog**, download a model.
For a 16 GB Mac, start with Qwen 3.5 9B 4-bit and a short context. Choose the
model on **Home**, click **Start Server**, then open **Playground** to chat.
You can also [send a request from Terminal](#send-a-chat-request).

The app bundles its runtime. For a global `ax-engine` shell command, use
Homebrew or the standalone archive. To verify the app download before
installing, run the installer in verification mode.

```bash
curl -fsSL https://download.automatosx.com/ax-engine-desktop/install | bash -s -- --verify-only
```

To install in an existing user-writable directory, pass
`--applications-dir "$HOME/Applications"` after `bash -s --`. To update the
app, quit it and rerun the installer, or choose **AX Engine → Check for
Updates…** in version 8.1.0 or later. [App guide](MACOS-APP.md) · [Updates](MACOS-UPDATES.md)

### Homebrew

Install the CLI, server, and benchmark tools, then start the server in Terminal.

```bash
brew install defai-digital/tap/ax-engine
ax-engine doctor
ax-engine serve qwen3.8-27b:axq
```

The first launch downloads the pinned Qwen 3.8 27B MXFP4 pack (about 17.4 GB)
and reuses it on subsequent launches. Allow about 20 GB of free disk and
prefer 32 GB or more of unified memory. On a 16 GB Mac, use
`ax-engine serve qwen3.5-9b` for a smaller model. To serve an existing pack,
pass its local directory to `ax-engine serve`.

### Send a chat request

Leave the app or CLI server running. From a second terminal, list the models
on the local endpoint.

```bash
curl -fsS http://127.0.0.1:31418/v1/models
```

Use the returned `data[].id` in the request body. This example uses the 27B
server started above.

```bash
curl -fsS http://127.0.0.1:31418/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64}'
```

Read the reply in `choices[0].message.content`. If the connection is refused,
check that the server has finished loading the model and confirm the port
shown by the app or CLI. [Server options](SERVER.md) · [Ports](PORTS.md)

<a id="homebrew-model-helpers"></a>

### Model download helpers

Current Homebrew and standalone builds share the native downloader:

```bash
ax-engine download qwen3.8-27b:axq
ax-engine serve qwen3.8-27b:axq --offline
```

To start the native CLI with an existing local directory, pass its path to
`ax-engine serve`. For a public model, use its alias or Hugging Face repository ID. For a gated or private model, acquire the artifacts with a
client authenticated to that repository and pass the local directory to
`ax-engine serve`. See [CLI download behavior](CLI.md#ax-engine).

Commands that prepare MTP sidecars, such as `download-mtp` and
`convert-mtplx`, still use Python. To use those helpers from a native CLI,
point `AX_ENGINE_PYTHON` at a Python environment with the download
dependencies installed:

```bash
python3.13 -m venv "$HOME/.local/share/ax-engine/download-env"
"$HOME/.local/share/ax-engine/download-env/bin/python" -m pip install \
  "ax-engine[download]>=8.1.0,<9"
export AX_ENGINE_PYTHON="$HOME/.local/share/ax-engine/download-env/bin/python"
```

### Homebrew troubleshooting

Artifacts produced by the self-contained release pipeline bundle the pinned
MLX runtime and precompiled `mlx.metallib`. Homebrew users do not need Xcode,
Python MLX, or the Metal Toolchain. Verify the installed layout and executable
startup with:

```bash
brew reinstall defai-digital/tap/ax-engine
brew test defai-digital/tap/ax-engine
ls "$(brew --prefix ax-engine)/libexec/libmlx.dylib"
ls "$(brew --prefix ax-engine)/libexec/mlx.metallib"
```

The `steipete/tap` trust warning sometimes shown by Homebrew is unrelated to
AX Engine.

**Linkage model:** GitHub release binaries are built against the pinned pip MLX
for source/wheel performance parity. The standalone tarball bundles
`libmlx.dylib`, `libjaccl.dylib`, and `mlx.metallib`; it contains no
builder-host rpath. Homebrew installs those same signed bytes under its
`bin/` and private `libexec/` layout without modifying Mach-O load commands.

```bash
ax-engine doctor
ax-engine-server --help
ax-engine-bench doctor
```

If `ax-engine-bench` / `ax-engine doctor` fails with
`Library not loaded: @rpath/libmlx.dylib`, the formula or archive predates the
self-contained runtime contract. Update the tap and reinstall:

```bash
brew update
brew reinstall defai-digital/tap/ax-engine
brew test defai-digital/tap/ax-engine
```

#### Gatekeeper warning on older releases

Current standalone and Homebrew releases use signed and notarized binaries.
If macOS blocks an older build, install the current release and verify the
download. [Release verification](RELEASING.md#standalone-verification-from-v830)

### Standalone download (no Homebrew)

The standalone `arm64` archive contains the signed and notarized executables
`ax-engine`, `ax-engine-server` and `ax-engine-bench`, the pinned MLX runtime
(`libmlx.dylib`, `libjaccl.dylib`, `mlx.metallib`), and the model helper
scripts. It needs no Python, Xcode, or Metal Toolchain to serve a ready local
model directory. Download the release and check the published SHA-256 digest before
extracting it.

```bash
(
  set -e
  cd "$(mktemp -d)"
  TAG=$(curl -fsSLI -o /dev/null -w '%{url_effective}' \
    https://github.com/defai-digital/ax-engine/releases/latest)
  TAG=${TAG##*/}
  ASSET="ax-engine-$TAG-macos-arm64.tar.gz"
  BASE="https://github.com/defai-digital/ax-engine/releases/download/$TAG"
  curl -fsSLO "$BASE/$ASSET"
  curl -fsSLO "$BASE/$ASSET.sha256"
  shasum -a 256 -c "$ASSET.sha256"
  mkdir -p "$HOME/.local/ax-engine"
  tar -xzf "$ASSET" -C "$HOME/.local/ax-engine"
)
```

Once the archive is installed, add its directory to your shell path and
verify that the CLI starts.

```bash
export PATH="$HOME/.local/ax-engine:$PATH"
ax-engine doctor
```

To keep the command available in new terminals, add the `export` line to
`~/.zprofile`. Keep the binaries and runtime files together. To upgrade,
repeat the download and verification steps. [Older releases with Minisign](MINISIGN.md)

### Python wheel (SDK, no Homebrew needed)

Use the [PyPI wheel](https://pypi.org/project/ax-engine/) to run inference inside
a Python process with `import ax_engine`, use integrations such as LangChain,
or manage the bundled CLI and server alongside Python automation. A dedicated
Python 3.12+ virtual environment lets your project pin the SDK and runtime
together. See the [Python SDK](sdk/python.md) for in-process examples.

If your application calls an existing AX Engine server, use its
[OpenAI-compatible HTTP API](API-COMPATIBILITY.md) with your usual client.

Without `uv` or Homebrew, use the official Python macOS installer:

1. Download the **Python 3.13** macOS installer (any 3.13.x) from
   [python.org](https://www.python.org/downloads/macos/) and run it.
2. Quit and reopen Terminal, then check `python3.13 --version`. Use
   `python3.13` explicitly, not `python3`.
3. Create a new environment and install AX Engine:

```bash
python3.13 -m venv "$HOME/.venvs/ax-engine"
source "$HOME/.venvs/ax-engine/bin/activate"
python -m pip install --upgrade pip
python -m pip install --upgrade "ax-engine>=8.1.0,<9"
ax-engine doctor
```

4. So that `ax-engine` is found in every new Terminal without activating the
   environment, add it to your `PATH`:

```bash
echo 'export PATH="$HOME/.venvs/ax-engine/bin:$PATH"' >> ~/.zprofile
```

If you already use `uv`, it can create the environment with an explicit
Python version instead:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --upgrade "ax-engine>=8.1.0,<9"
python -c 'import importlib.metadata; print(importlib.metadata.version("ax-engine"))'
which -a ax-engine
ax-engine doctor
```

The current macOS arm64 wheel exposes `ax-engine` and `ax-engine-server` and
bundles `ax-engine-bench` behind the Python entrypoints, so a wheel-only install
can still serve and diagnose. If pip cannot find a matching release for your
platform, first check the interpreter and platform requirements in
[Python installation troubleshooting](#python-installation-troubleshooting),
then confirm that your configured package index is current. The wheel
bundles AX and MLX Metal runtime assets used by normal serving; Xcode and
Apple's Metal Toolchain are only required when you build from source, run
developer diagnostics, or rebuild AX Metal kernels.

The wheel and Homebrew formula both install commands named `ax-engine` and
`ax-engine-server`. If you install both, an active virtual environment normally
shadows `/opt/homebrew/bin`; check `which -a ax-engine` and use one installation
channel in each shell to avoid running mismatched versions.

#### Python installation troubleshooting

The wheel requires **Python 3.12+**, macOS 26.2 or later, and Apple Silicon
(M2 or later for 8.x, M5 or later for official GPU support starting in 9.0.0).
A generic `python3` command may select an older interpreter, including Python
3.9.6. Check the interpreter in the active environment:

```bash
python --version
python -m pip --version
```

If pip reports `No matching distribution found` or ignores releases requiring
another Python version, check these requirements before retrying. Upgrading
pip does not upgrade Python, and an existing virtual environment keeps the
interpreter version used to create it. A subsequent `ax-engine: command not
found` can mean the package was never installed successfully.

Common failures and their fixes:

| Symptom | Cause | Fix |
| --- | --- | --- |
| `No matching distribution found for ax-engine` | Python older than 3.12, or macOS older than 26 | Check `python --version` and `sw_vers -productVersion`. Recreate the environment with Python 3.13 below. |
| pip accepts the wheel on macOS 26.0 or 26.1 | The `macosx_26_0_arm64` wheel tag uses the major macOS version. The bundled AX Engine binaries require 26.2. | Update macOS to 26.2 or later. |
| Dependency resolution fails with the `download` extra | A dependency lacks a compatible wheel or version for the environment | Install the base `ax-engine` wheel for in-process inference, or use a fresh Python 3.13 environment for the Python download helpers |
| `ax-engine: command not found` in a new Terminal | The virtual environment is not active and not on `PATH` | `source "$HOME/.venvs/ax-engine/bin/activate"`, or add `$HOME/.venvs/ax-engine/bin` to `PATH` |
| `python3.13: command not found` after the installer | Terminal opened before the install | Quit and reopen Terminal, or call `/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13` |
| `xcode-select: note: No developer tools were found` prompt | Bare `python3`/`git` ran without Xcode Command Line Tools | Cancel it and use `python3.13` from python.org; AX Engine itself does not need Xcode |
| `Repository Not Found` / `401` while downloading a model | The snapshot is not publicly downloadable | Choose a public snapshot from the [AutomatosX collection](https://huggingface.co/AutomatosX/models?sort=alphabetical); `qwen3.8-27b:axq` is public |

To recover from an older virtual environment, deactivate it and create a
separate Python 3.13 environment, preserving the original environment. Install
Python 3.13 from python.org first; Homebrew is not required:

```bash
deactivate  # Run only if a virtual environment is active.
python3.13 -m venv "$HOME/.venvs/ax-engine-py313"
source "$HOME/.venvs/ax-engine-py313/bin/activate"
python --version
python -m pip install --upgrade pip
python -m pip install --upgrade "ax-engine>=8.1.0,<9"
ax-engine doctor
```

If `python3.13` is not on your `PATH` after the official installer finishes,
reopen Terminal or use
`/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13` to create
the environment. If you already have Homebrew, `brew install python@3.13` is
an optional alternative to the official installer.

### Source

Use source builds for development, local examples, or changes that have not
been tagged yet. Install Python 3.13 as described in the wheel setup above.
Source is the advanced fallback when neither Homebrew nor pip has the current
tagged release. Install Xcode first, open it once to finish
Apple's setup prompts, then install the Metal Toolchain component:

```text
brew install protobuf
xcodebuild -downloadComponent metalToolchain
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip maturin
python -m pip install "mlx==$(cat mlx.version)"
# Server needs release-server (panic=unwind) so worker panic containment works.
# See docs/SERVER.md and Cargo.toml [profile.release-server].
bash scripts/cargo-pinned.sh build --profile release-server -p ax-engine-server
bash scripts/cargo-pinned.sh build --release -p ax-engine-bench
# Python extension: use release-pyext (unwind), not --release (abort).
maturin develop --profile release-pyext
export PATH="$PWD/target/release-server:$PWD/target/release:$PATH"
ax-engine doctor
bash scripts/check-mlx-version.sh
```

The Cargo wrapper reads `rust-toolchain.toml` and selects the matching Cargo,
compiler, rustdoc, and Cargo subcommands. This prevents an unrelated Rust
installation earlier on `PATH` from changing child-tool selection. Use the
wrapper for `test`, `fmt`, and `clippy` as well. Wheel builds select the same
toolchain automatically.

The repo pins the admitted MLX version in `mlx.version` at the repo root, and
`crates/mlx-sys/build.rs` enforces it at link time: builds fail loudly if the
resolved MLX is a different version (`AX_MLX_VERSION_OVERRIDE=1` to
experiment) or the Homebrew formula (`AX_MLX_ALLOW_HOMEBREW=1` for bring-up
only). The build also consults the repo-local `.venv` even when it is not
activated, so a bare `cargo build` on a dev machine cannot silently drift to
another MLX install. `scripts/check-mlx-version.sh` verifies the same
contract without compiling: pinned version, wheel-bundled `libmlx.dylib`, and
non-Homebrew provenance. It reports `LC_BUILD_VERSION` for diagnosis, but does
not use `minos` as a NAX proxy: the admitted PyPI MLX 0.32.3 wheel reports
`minos 26.2`; older admitted wheels reported lower deployment targets while
still containing certified kernels. Bumping the pin is deliberate: update
`mlx.version`, rerun the qmm microbench parity gate and the bit-exactness
suites, and only then trust results.

> [!IMPORTANT]
> Install `mlx` with `pip`, not `brew install mlx`. Homebrew's `mlx` formula
> is not the admitted, byte-identical runtime used for AX Engine's release and
> performance qualification. Some Homebrew builds have also shown materially
> different Metal backend performance. `minos` alone does not establish which
> kernels are present, so the build and release gates use pinned version,
> wheel provenance, exact asset digests, and runtime tests instead.
> `crates/mlx-sys/build.rs` prefers a pip-installed `mlx` when both are
> present; install it into the active venv before `cargo build`. See
> `scripts/build-pypi-wheel.sh`'s header comment for the full investigation.

Run the Python test slice from the same environment with:

```text
python -m pip install pytest
python -m pytest python/tests
```

## Requirements

- macOS 26 (Tahoe) or later for runtime admission. Prebuilt app, Homebrew,
  wheel, and standalone binaries require **macOS 26.2 or later**
- Apple Silicon: **M5 or later** for GPU tuning. AX Engine 8.x also supports
  M3–M4, with M2 on a best-effort basis. From 9.0.0, M1–M4 can run on a
  best-effort basis without a hardware override.
  - **Light host (16 GB):** base Mac mini M4 and similar — one compact Qwen
    3.5 9B pack (4-bit preferred; 6-bit works with less free RAM), short
    context only
  - **Full local server (32 GB+):** multi-model serving, longer contexts, and
    larger packs (27B/35B class). **Mac Mini M5 Pro 64G RAM** is the primary
    27B host. **MacBook Pro M5 Max 128 GB** is the Flash Next qualification
    standard
- Rust pinned by `rust-toolchain.toml` (**1.99.1**) for source builds.
  `Cargo.toml` records 1.88 as the minimum language version. Use the pin so
  another Rust install earlier on `PATH` does not replace it
- `mlx` for source-built MLX runtime binaries, at the version in `mlx.version`
  (currently 0.33.0)
- a running `mlx_lm.server` for `mlx_lm_delegated`
- a llama.cpp server or CLI target for `llama_cpp`

Published performance is measured on M5-class Macs. A base Mac mini M4 with 16 GB
is a light single-model host. Multi-model and large-pack evidence still comes
from **32 GB+** hosts. Flash Next qualification stays on MacBook Pro M5 Max
128 GB.

Runtime surfaces fail closed when a backend is unavailable instead of silently
pretending support exists.

Wired-memory control is available on supported M2-or-newer Macs, including
base, Pro, Max and Ultra variants; it does not require M5. The current automatic
Tiel **no-wire** optimization is narrower: audited export metadata, M5 Max,
at least 128 GiB, no expert streaming and no numeric operator override.
Other hosts retain the existing wiring policy. This tuning guard does not
reject otherwise supported models or hosts. Model memory requirements still
apply. See [Tiel residency policy and overrides](mtp/tiel-prefill-diagnostics.md#residency-policy-for-the-audited-m5-max-exports).

## Getting a Model

AX Engine loads safetensors for supported architectures using a
`model-manifest.json`. Public AutomatosX packs can include prepared MTP
sidecars or assistant weights. Public community checkpoints can be fetched
by exact `org/repo` ID. The runtime validates the model layout on load.
See [Supported Models](SUPPORTED-MODELS.md) and the
[live AutomatosX catalog](https://huggingface.co/AutomatosX/models).

### Path A — GUI or CLI

Use [AX Engine for macOS](MACOS-APP.md) for graphical operation. The TUI has
been retired. The CLI remains available for scripts and local model paths.

```text
ax-engine download --list              # list managed aliases
ax-engine serve qwen3.8-27b:axq --port 31418
# Require the pinned Qwen 3.8 27B AXQ MXFP4 MTP cache
ax-engine serve qwen3.8-27b:axq --offline --port 31418
# Compact community model for lower-memory Macs
ax-engine serve qwen3.5-9b --port 31418
# Embedding sibling for /v1/embeddings
ax-engine download mlx-community/embeddinggemma-300m-8bit
```

**Qwen 3.8 27B AXQ.** Primary optimization target. Checkpoint Tier 1. MTP Tier 2 pending. AX certification record: Candidate (gates open).
The default selector `qwen3.8-27b:axq` uses the pinned MXFP4 MTP pack. Model MTP requires explicit opt-in.
[Qwen 3.8 27B AXQ certification](model-certifications/qwen3.8-27b-axq.md).
`qwen3.6-27b:axq` remains an explicit secondary AXQ candidate;
[its certification gates](model-certifications/qwen3.6-27b-axq.md) are still
open and its 8-hour soak is 3.6 evidence, not 3.8.

To keep a second allowlisted model resident, use `POST /v1/model/load` with
`load_mode=add` and `make_default=false`. The pinned Qwen 3.8 27B MXFP4
pack can remain the chat default while Qwen3-Embedding 0.6B serves embeddings
from the same process. [Supported models and example](SERVER.md#multi-model-serving).

Use the pinned MXFP4 alias for the Flash Next Candidate on a MacBook Pro
M5 Max 128 GB.

```sh
ax-engine serve qwen3.8-flash-next:axq
```

The current source defaults to one resident active request, a 32,768-token
combined prompt and output budget, and direct decoding. On the verified
internal startup SSD, the loader automatically selects aligned buffered reads
for the published MXFP4 layout. The signed benchmark measures HTTP readiness
from process start after the pack is available locally.
[Flash Next profile and evidence](model-certifications/qwen3.8-flash-next.md#current-mxfp4-evidence).

### Path B — Python API

`download_model()` downloads weights through `huggingface-hub`, resolves the cache
snapshot, and auto-generates the manifest:

```python
from ax_engine import download_model
path = download_model("mlx-community/Qwen3-4B-4bit")
print(path)  # Local directory containing the weights and model manifest.
```

Install with
`python -m pip install --upgrade "ax-engine[download]>=8.1.0,<9"`.

Or via the script:

```text
python scripts/download_model.py mlx-community/Qwen3-4B-4bit
python scripts/download_model.py mlx-community/Qwen3-4B-4bit --json
```

Models land in the Hugging Face Hub cache shared with `mlx-lm`.
The downloader accepts public embedding repositories as well. To verify that
a specific model is available, check the repository and revision before
downloading.

### Path C — raw Hugging Face checkpoint

For a supported raw checkpoint already on disk, generate its manifest and
serve the directory. AX Engine applies the supported Hugging Face weight
transforms at load time:

```text
ax-engine-bench generate-manifest /path/to/model
ax-engine serve /path/to/model --offline
```

Use a consistent source layout throughout the directory. A partially converted
checkpoint can fail validation.

### Manifest generation

Direct MLX models use a `model-manifest.json`. The native CLI generates it as
needed. The Python download helpers use a bundled or installed
`ax-engine-bench`, or Cargo in a source checkout. To run it manually:

```text
ax-engine-bench generate-manifest /path/to/model     # installed
bash scripts/cargo-pinned.sh run -p ax-engine-core --bin generate-manifest -- /path/to/model  # from source
```

## Runtime paths

The CLI and app select the native MLX runtime for supported model packs. For
other models, the server and benchmark tools can delegate text generation to
a running `mlx_lm.server` or use a llama.cpp backend for GGUF models.
[Supported models](SUPPORTED-MODELS.md) · [CLI backend options](CLI.md)

To integrate a client, see the [SDK guides](sdk/README.md). To develop or
benchmark the runtime, see [Architecture](ARCHITECTURE.md),
[Testing](TESTING.md), and [Benchmarks](BENCHMARKS.md).
