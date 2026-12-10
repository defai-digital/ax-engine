#!/usr/bin/env bash
# Build the ax-engine PyPI wheel for macOS arm64.
#
# The resulting wheel is self-contained: libmlx.dylib is
# bundled by delocate so the user does not need Homebrew at install time.
#
# Prerequisites (one-time):
#   pip install maturin delocate
#
# MLX source: this script pip-installs `mlx` itself (see step 0 below) and
# links/bundles from THAT build rather than Homebrew. Homebrew's `mlx`
# formula has lagged the pip wheel's Metal backend quality on macOS 26.x
# hosts (smaller dylib, slower prefill observed vs the admitted pin). Do not
# switch this back to `brew --prefix mlx` without re-verifying parity.
# Official PyPI wheels can have different LC_BUILD_VERSION minimums by
# platform. Dylib minos is not a NAX proxy. mlx-sys/build.rs refuses Homebrew
# provenance; step 0 mirrors that by rejecting Homebrew-resolved lib paths.
#
# Environment variables (optional):
#   MLX_LIB_DIR          — path to dir containing libmlx.dylib
#                           (default: resolved from the pip-installed `mlx`)
#   MLX_INCLUDE_DIR      — path to dir containing mlx/*.h
#                           (default: <MLX_LIB_DIR>/../include)
#   MLX_METALLIB         — path to mlx.metallib
#                           (default: <MLX_LIB_DIR>/mlx.metallib)
#
# Usage:
#   bash scripts/build-pypi-wheel.sh            # build only
#   bash scripts/build-pypi-wheel.sh --publish  # build + upload to PyPI
set -euo pipefail

# True if $1 >= $2, comparing dotted-numeric versions (e.g. macOS minos
# strings) numerically rather than lexicographically.
version_ge() {
    local left right
    left="$(printf '%s\n' "$1" | sed -E 's/(\.0)+$//')"
    right="$(printf '%s\n' "$2" | sed -E 's/(\.0)+$//')"
    [[ "$(printf '%s\n%s\n' "$right" "$left" | sort -V | tail -1)" == "$left" ]]
}

verify_mlx_runtime_minos() {
    local runtime_lib="$1" floor="$2" minos
    if ! minos="$(otool -arch arm64 -l "$runtime_lib" | awk '
        $1 == "Load" && $2 == "command" { build = 0 }
        $1 == "cmd" && $2 == "LC_BUILD_VERSION" { build = 1; next }
        build && $1 == "minos" && !found { print $2; found = 1 }
    ')" || [[ -z "$minos" ]]; then
        echo "error: could not determine macOS minos for $runtime_lib"
        return 1
    fi
    if ! version_ge "$floor" "$minos"; then
        echo "error: $runtime_lib needs macOS $minos, above the wheel's macOS floor $floor."
        echo "       Build on a macOS ${floor%%.*} host or use the pinned macosx_${floor%%.*}_0 mlx and mlx-metal wheel pair."
        return 1
    fi
    echo "    using $runtime_lib (minos $minos)"
}

WHEEL_OUT="target/wheels"
DELOCATED_OUT="${WHEEL_OUT}/delocated"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "$SCRIPT_DIR/lib/rust-toolchain.sh"
ax_use_pinned_rust "$REPO_ROOT"

cd "$REPO_ROOT"

# ── 0. Ensure a correctly-built MLX (pip wheel) is available ──────────────
# See the file header for why this must be pip's mlx, not Homebrew's.
echo "==> Ensuring a correctly-built MLX (pip wheel) is available..."
# Pinned in mlx.version (repo root); mlx-sys/build.rs enforces the same pin.
MLX_PIN="$(tr -d '[:space:]' < "$REPO_ROOT/mlx.version")"
python3 -m pip install --upgrade --quiet "mlx==${MLX_PIN}"
MLX_PIP_DIR="$(python3 -c 'import mlx, pathlib; print(pathlib.Path(list(mlx.__path__)[0]))')"
for runtime_name in libmlx.dylib libjaccl.dylib; do
    if [[ ! -s "$MLX_PIP_DIR/lib/$runtime_name" ]]; then
        echo "error: pip-installed mlx has no non-empty lib/$runtime_name at $MLX_PIP_DIR"
        exit 1
    fi
done
export MLX_LIB_DIR="${MLX_LIB_DIR:-$MLX_PIP_DIR/lib}"
export MLX_INCLUDE_DIR="${MLX_INCLUDE_DIR:-$MLX_LIB_DIR/../include}"
case "$MLX_LIB_DIR" in
    */Cellar/mlx/*|*/opt/mlx/*|*/homebrew/opt/mlx/*|*/linuxbrew/opt/mlx/*)
        echo "error: MLX_LIB_DIR is under Homebrew ($MLX_LIB_DIR)."
        echo "       AX wheels must link the pip mlx pin, not Homebrew (see mlx-sys)."
        exit 1
        ;;
esac
if command -v brew >/dev/null 2>&1; then
    brew_mlx="$(brew --prefix mlx 2>/dev/null || true)"
    if [[ -n "$brew_mlx" && "$MLX_LIB_DIR" == "$brew_mlx"* ]]; then
        echo "error: MLX_LIB_DIR is under Homebrew ($MLX_LIB_DIR)."
        echo "       AX wheels must link the pip mlx pin, not Homebrew (see mlx-sys)."
        exit 1
    fi
fi

# ── macOS floor ────────────────────────────────────────────────────────────
# Keep a high deployment target for shipped ax-engine binaries so release
# wheels stay on the macOS 26.2+ product floor regardless of the pip MLX
# dylib's own minos. Override only when deliberately
# retargeting the wheel.
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-26.2}"
# maturin's wheel platform tag comes from Python's own sysconfig.get_platform(),
# which reflects the interpreter's *compile-time* MACOSX_DEPLOYMENT_TARGET, not
# this shell's env var — on this host that's baked in as 26.0 (any
# Homebrew-built Python has the same MacOS.version.major.minor truncation as
# the mlx formula; see the file header). _PYTHON_HOST_PLATFORM is the
# standard override distutils/setuptools/maturin respect for exactly this;
# it makes maturin compile every binary with the correct deployment target
# even though the *final* wheel filename won't reflect it (see step 5b: delocate
# deliberately zeros the minor version for any macOS 11+ tag, so the wheel ends
# up named macosx_${major}_0 regardless — the real guarantee we need is that
# every bundled binary's actual minos is >= MACOSX_DEPLOYMENT_TARGET, verified
# directly in step 5b rather than trusting the filename).
export _PYTHON_HOST_PLATFORM="${_PYTHON_HOST_PLATFORM:-macosx-${MACOSX_DEPLOYMENT_TARGET}-arm64}"
DEPLOYMENT_MAJOR="${MACOSX_DEPLOYMENT_TARGET%%.*}"
EXPECTED_PLAT_TAG="macosx_${DEPLOYMENT_MAJOR}_0_arm64"

# Both vendored dylibs must load at the product floor. MLX 0.32.5 added a
# macosx_27_0 wheel, which pip selects on macOS 27 unless we use the 26 pair.
for runtime_name in libmlx.dylib libjaccl.dylib; do
    verify_mlx_runtime_minos "$MLX_LIB_DIR/$runtime_name" "$MACOSX_DEPLOYMENT_TARGET"
done

verify_wheel_member() {
    local wheel="$1"
    local member="$2"
    python3 - "$wheel" "$member" <<'PY'
import sys
import zipfile

wheel, member = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(wheel) as zf:
    try:
        info = zf.getinfo(member)
    except KeyError:
        raise SystemExit(f"error: wheel missing required member: {member}")
    if info.file_size == 0:
        raise SystemExit(f"error: wheel member is empty: {member}")
    print(f"    verified: {member} ({info.file_size} bytes)")
PY
}

# ── 1. Verify prerequisites ────────────────────────────────────────────────
for tool in maturin delocate-wheel delocate-listdeps; do
    if ! command -v "$tool" &>/dev/null; then
        echo "error: '$tool' not found — install with: pip install maturin delocate"
        exit 1
    fi
done

# ── 2. Clean output dirs so stale wheels can't be mistaken for new ones ───
rm -f "${WHEEL_OUT}"/ax_engine-*.whl
rm -f "${DELOCATED_OUT}"/ax_engine-*.whl
mkdir -p "$WHEEL_OUT" "$DELOCATED_OUT"

# ── 3. Build ax-engine-server and ax-engine-bench; stage into wheel data dir ─
# Server uses --profile release-server (inherits release opts, panic=unwind) so
# the generation worker's catch_unwind containment can retire a panicking
# model without SIGABRTing the whole process. Bench/CLI keep plain --release
# (panic=abort). See Cargo.toml [profile.release-server] and docs/SERVER.md.
echo "==> Building ax-engine-server (release-server) and ax-engine-bench (release)..."
cargo build --profile release-server -p ax-engine-server
cargo build --release -p ax-engine-bench

SERVER_BIN="$REPO_ROOT/target/release-server/ax-engine-server"
if [[ ! -f "$SERVER_BIN" ]]; then
    echo "error: expected binary at $SERVER_BIN after cargo build"
    exit 1
fi

BENCH_BIN="$REPO_ROOT/target/release/ax-engine-bench"
if [[ ! -f "$BENCH_BIN" ]]; then
    echo "error: expected binary at $BENCH_BIN after cargo build"
    exit 1
fi

# The native `ax-engine` binary provides public downloads and orchestration
# without requiring Python in standalone or macOS app distributions.
NATIVE_BIN="$REPO_ROOT/target/release/ax-engine"
if [[ ! -f "$NATIVE_BIN" ]]; then
    echo "error: expected binary at $NATIVE_BIN after cargo build"
    exit 1
fi

SCRIPTS_DIR="$REPO_ROOT/python/ax_engine/_bin"
mkdir -p "$SCRIPTS_DIR"
cp "$SERVER_BIN" "$SCRIPTS_DIR/ax-engine-server"
chmod +x "$SCRIPTS_DIR/ax-engine-server"
echo "    staged: $SCRIPTS_DIR/ax-engine-server"
cp "$BENCH_BIN" "$SCRIPTS_DIR/ax-engine-bench"
chmod +x "$SCRIPTS_DIR/ax-engine-bench"
echo "    staged: $SCRIPTS_DIR/ax-engine-bench"
cp "$NATIVE_BIN" "$SCRIPTS_DIR/ax-engine"
chmod +x "$SCRIPTS_DIR/ax-engine"
echo "    staged: $SCRIPTS_DIR/ax-engine"

# ── 3b. Stage MLX runtime companions that delocate cannot infer. ────────
# pyproject.toml stages these files under python/ax_engine.dylibs. Delocate
# cannot start with ax_engine/.dylibs already present, so step 5 moves them
# beside delocate's bundled libmlx.dylib and regenerates RECORD. libjaccl must
# be staged explicitly: MLX 0.32 still ships it, but libmlx no longer has a
# load-command dependency that lets delocate discover it.
# Copy it from the same pip MLX resolved in step 0 (not Homebrew — see the file
# header) so the build is self-contained and consistent on CI and local Macs.
echo "==> Staging MLX runtime companions into the wheel data dir..."
MLX_METALLIB="${MLX_METALLIB:-$MLX_LIB_DIR/mlx.metallib}"
if [[ ! -f "$MLX_METALLIB" ]]; then
    echo "error: mlx.metallib not found at '$MLX_METALLIB'"
    echo "       expected it alongside the pip-installed mlx's libmlx.dylib "
    echo "       (MLX_LIB_DIR=$MLX_LIB_DIR); set MLX_METALLIB to override"
    exit 1
fi
METALLIB_DIR="$REPO_ROOT/python/ax_engine.dylibs"
mkdir -p "$METALLIB_DIR"
cp -f "$MLX_METALLIB" "$METALLIB_DIR/mlx.metallib"
echo "    staged: $METALLIB_DIR/mlx.metallib ($(wc -c < "$METALLIB_DIR/mlx.metallib" | tr -d ' ') bytes)"
MLX_JACCL="$MLX_LIB_DIR/libjaccl.dylib"
cp -f "$MLX_JACCL" "$METALLIB_DIR/libjaccl.dylib"
echo "    staged: $METALLIB_DIR/libjaccl.dylib ($(wc -c < "$METALLIB_DIR/libjaccl.dylib" | tr -d ' ') bytes)"

# ── 3c. Stage AX Metal runtime assets into the wheel data dir. ─────────────
# Keep the package-owned copy self-contained: _setup_bundled_metal() writes a
# build_report.json that resolves paths under ax_engine/_metal after pip install.
echo "==> Building bundled AX Metal runtime assets..."
AX_METAL_PACKAGE_DIR="$REPO_ROOT/python/ax_engine/_metal"
AX_METAL_PACKAGE_MANIFEST_DIR="$AX_METAL_PACKAGE_DIR/metal"
AX_METAL_PACKAGE_KERNEL_DIR="$AX_METAL_PACKAGE_MANIFEST_DIR/kernels"
AX_METAL_PACKAGE_BUILD_DIR="$AX_METAL_PACKAGE_DIR/build"
mkdir -p "$AX_METAL_PACKAGE_KERNEL_DIR" "$AX_METAL_PACKAGE_BUILD_DIR"
cp -f "$REPO_ROOT/metal/phase1-kernels.json" "$AX_METAL_PACKAGE_MANIFEST_DIR/phase1-kernels.json"
cp -f "$REPO_ROOT/metal/kernels/phase1_dense_path.metal" "$AX_METAL_PACKAGE_KERNEL_DIR/phase1_dense_path.metal"
"$BENCH_BIN" metal-build \
    --manifest "$AX_METAL_PACKAGE_MANIFEST_DIR/phase1-kernels.json" \
    --output-dir "$AX_METAL_PACKAGE_BUILD_DIR"
echo "    staged: $AX_METAL_PACKAGE_BUILD_DIR/ax_phase1_dense_path.metallib ($(wc -c < "$AX_METAL_PACKAGE_BUILD_DIR/ax_phase1_dense_path.metallib" | tr -d ' ') bytes)"

# ── 4. Build the wheel ─────────────────────────────────────────────────────
# Use the release-pyext profile (Cargo.toml), not --release: it inherits the
# workspace release profile but keeps panic="unwind" instead of "abort", so
# PyO3's catch_unwind can actually turn a Rust panic into a catchable Python
# exception instead of aborting the whole embedding process. --release would
# silently defeat that safety net for every wheel this script produces.
echo "==> Building wheel (release-pyext, target $EXPECTED_PLAT_TAG)..."
maturin build --profile release-pyext --out "$WHEEL_OUT"

# Use a glob expansion instead of ls+sort so we get exactly what was just built.
# After the clean above there should be exactly one match.
wheels=("${WHEEL_OUT}"/ax_engine-*.whl)
if [[ ${#wheels[@]} -ne 1 || ! -f "${wheels[0]}" ]]; then
    echo "error: expected exactly one wheel in $WHEEL_OUT after build, found: ${wheels[*]}"
    exit 1
fi
WHEEL="${wheels[0]}"
echo "    built: $WHEEL"

# ── 5. Delocalize — bundle libmlx into the wheel ──────────────────────────
echo "==> Delocalizing wheel (bundling dylibs)..."
# --require-archs ensures we only accept arm64 (Apple Silicon only)
# Export the pip runtime directory so delocate can resolve every dependency
# that is present in the current MLX load-command graph. Runtime companions
# with no dependency edge are staged explicitly above.
DYLD_LIBRARY_PATH="$MLX_LIB_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
DYLD_FALLBACK_LIBRARY_PATH="$MLX_LIB_DIR${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}" \
    delocate-wheel --require-archs arm64 -w "$DELOCATED_OUT" "$WHEEL"

delocated_wheels=("${DELOCATED_OUT}"/ax_engine-*.whl)
if [[ ${#delocated_wheels[@]} -ne 1 || ! -f "${delocated_wheels[0]}" ]]; then
    echo "error: delocate-wheel did not produce a wheel in $DELOCATED_OUT"
    exit 1
fi
DELOCATED="${delocated_wheels[0]}"
echo "    delocated: $DELOCATED"

echo "==> Bundled dependencies:"
delocate-listdeps "$DELOCATED"

# MLX resolves runtime companions relative to libmlx.dylib's current binary
# dir. Maturin staged them outside the package so delocate could create
# .dylibs; now atomically move them beside libmlx and regenerate wheel RECORD.
echo "==> Placing MLX runtime companions beside bundled libmlx.dylib..."
python3 scripts/repair_mlx_metallib_wheel.py "$DELOCATED"

# Keep this guard after repair so a release cannot silently regress native pip inference.
echo "==> Verifying bundled MLX runtime assets..."
verify_wheel_member "$DELOCATED" "ax_engine/.dylibs/libmlx.dylib"
verify_wheel_member "$DELOCATED" "ax_engine/.dylibs/libjaccl.dylib"
verify_wheel_member "$DELOCATED" "ax_engine/.dylibs/mlx.metallib"

echo "==> Verifying bundled AX Metal runtime assets..."
verify_wheel_member "$DELOCATED" "ax_engine/_metal/build/ax_phase1_dense_path.metallib"
verify_wheel_member "$DELOCATED" "ax_engine/_metal/build/ax_phase1_dense_path.air"
verify_wheel_member "$DELOCATED" "ax_engine/_metal/metal/phase1-kernels.json"
verify_wheel_member "$DELOCATED" "ax_engine/_metal/metal/kernels/phase1_dense_path.metal"

echo "==> Verifying bundled command binaries..."
verify_wheel_member "$DELOCATED" "ax_engine/_bin/ax-engine-server"
verify_wheel_member "$DELOCATED" "ax_engine/_bin/ax-engine-bench"
verify_wheel_member "$DELOCATED" "ax_engine/_bin/ax-engine"

# ── 5b. Guard the platform tag ─────────────────────────────────────────────
# Refuse to ship a wheel whose tag major version is wrong (e.g. reverted to
# some ancient default). delocate deliberately zeros the minor version for
# any macOS 11+ tag (its own documented policy: point releases don't gate
# wheel-tag compatibility in general — pip's tagging convention has no way to
# express "macOS 26.2 specifically", only "macOS 26 or later"), so
# EXPECTED_PLAT_TAG is major-only; do not "fix" this by forcing a
# macosx_26_2 filename.
echo "==> Verifying wheel platform tag..."
if [[ "$(basename "$DELOCATED")" != *"-${EXPECTED_PLAT_TAG}.whl" ]]; then
    echo "error: wheel is not tagged ${EXPECTED_PLAT_TAG}: $(basename "$DELOCATED")"
    exit 1
fi
echo "    verified platform tag: ${EXPECTED_PLAT_TAG}"

# ── 5c. Guard ax-engine product binaries' actual minos ─────────────────────
# The wheel tag can't express our real requirement (see 5b), so verify it
# directly on the Mach-O we compile: extension modules and `_bin/*` must have
# LC_BUILD_VERSION minos >= MACOSX_DEPLOYMENT_TARGET. Delocate also vendors
# the admitted pip MLX runtime (`libmlx.dylib`, `libjaccl.dylib`) into
# `ax_engine.dylibs/`; the early check caps their minos at the product floor
# but they may legitimately target an older release.
#
# is_ax_engine_product_macho REL_PATH — 0 if REL_PATH is an ax-engine binary
# we built and must meet MACOSX_DEPLOYMENT_TARGET; 1 for vendored runtime.
is_ax_engine_product_macho() {
    local rel="${1#./}"
    case "$rel" in
        */libmlx.dylib|libmlx.dylib|*/libjaccl.dylib|libjaccl.dylib)
            return 1
            ;;
        ax_engine/_bin/*|*/ax_engine/_bin/*)
            return 0
            ;;
        ax_engine/_ax_engine*|*/ax_engine/_ax_engine*)
            return 0
            ;;
        ax_engine/*.so|*/ax_engine/*.so)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

echo "==> Verifying ax-engine product binaries' minos..."
INSPECT_DIR="$(mktemp -d)"
trap 'rm -rf "$INSPECT_DIR"' EXIT
unzip -q "$DELOCATED" -d "$INSPECT_DIR"
bad_binaries=()
skipped_vendor=()
while IFS= read -r -d '' f; do
    if file "$f" | grep -q "Mach-O"; then
        rel="${f#"$INSPECT_DIR"/}"
        minos="$(otool -l "$f" | awk '/LC_BUILD_VERSION/{f=1} f && /minos/{print $2; exit}')"
        [[ -z "$minos" ]] && continue
        if ! is_ax_engine_product_macho "$rel"; then
            if ! version_ge "$minos" "$MACOSX_DEPLOYMENT_TARGET"; then
                skipped_vendor+=("$rel (minos $minos, vendored)")
            fi
            continue
        fi
        if ! version_ge "$minos" "$MACOSX_DEPLOYMENT_TARGET"; then
            bad_binaries+=("$rel (minos $minos)")
        fi
    fi
done < <(find "$INSPECT_DIR" -type f -print0)
if [[ ${#skipped_vendor[@]} -gt 0 ]]; then
    echo "    note: vendored MLX runtime below product floor (expected for pip pin):"
    printf '       %s\n' "${skipped_vendor[@]}"
fi
if [[ ${#bad_binaries[@]} -gt 0 ]]; then
    echo "error: ax-engine product binaries with minos below ${MACOSX_DEPLOYMENT_TARGET}:"
    printf '       %s\n' "${bad_binaries[@]}"
    echo "       refusing to ship a wheel whose own binaries fall below the"
    echo "       product macOS floor (MACOSX_DEPLOYMENT_TARGET)"
    exit 1
fi
echo "    verified: ax-engine product Mach-O binaries have minos >= ${MACOSX_DEPLOYMENT_TARGET}"

echo "==> Verifying isolated native wheel import..."
python3 "$SCRIPT_DIR/check_wheel_native_import.py" "$INSPECT_DIR"

# ── 6. Optionally publish ──────────────────────────────────────────────────
if [[ "${1:-}" == "--publish" ]]; then
    echo "==> Publishing to PyPI..."
    maturin upload "$DELOCATED"
fi

echo ""
echo "Done. Wheel ready at: $DELOCATED"
