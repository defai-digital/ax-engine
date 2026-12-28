# Minisign for older releases and macOS app distribution

Starting with v8.3.0, standalone GitHub and Homebrew releases use
[Developer ID, Apple notarization and SHA-256](RELEASING.md#standalone-verification-from-v830).
For an older release with `.minisig` files, use the public key from a trusted
checkout and follow the verification steps below. The separate
[macOS app distribution](MACOS-DISTRIBUTION.md) still uses Minisign.

## Key files

Default paths (the shared AX product signing key):

```text
~/signkey/ax.sec
~/signkey/ax.pub
```

Override them with `AX_MINISIGN_SECRET_KEY` / `AX_MINISIGN_PUBLIC_KEY` or the
`--secret-key` / `--public-key` flags.

## Generate the keypair

```bash
bash scripts/minisign-keygen.sh
```

`minisign` prompts for a password and writes the keypair to `~/signkey`. The
script sets the directory to mode `700`, the secret key to `600`, and the public
key to `644`. It refuses to overwrite an existing keypair unless you pass
`--force` (key rotation).

For a short-lived local test key only, generate an unencrypted key:

```bash
bash scripts/minisign-keygen.sh --allow-unencrypted-test-key
```

Do **not** use an unencrypted key for releases. Use `--dry-run` to preview.

## Pinned release public key

The repository key for legacy standalone releases is `docs/ax-minisign.pub`.

`scripts/minisign-artifact.sh` also supports an explicit environment pin for
manual and CI signing:

Set the pin in your shell rc or CI secret:

```bash
export AX_MINISIGN_PINNED_PUBLIC_KEY="$(sed -n '2p' docs/ax-minisign.pub)"
```

When set, the signer reads the public key material from `~/signkey/ax.pub` and
fails closed on mismatch. Direct signer invocations remain unpinned when the
variable and `--pinned-public-key` are both omitted.

To override per-invocation:

```bash
scripts/minisign-artifact.sh --pinned-public-key 'RWS...' artifact.tar.gz
```

## Sign release artifacts

To sign an individual artifact manually, run the helper directly.

```bash
scripts/minisign-artifact.sh path/to/artifact.tar.gz
```

It creates `artifact.tar.gz.minisig` beside the artifact and verifies it against
the public key. Useful flags:

```text
--secret-key <path>         Override the secret key path.
--public-key <path>         Override the public key path.
--public-key-string <key>   Verify with a raw public key string (no file needed).
--signature-dir <dir>       Write all .minisig files into this directory.
--trusted-comment <text>    Override the trusted comment.
--untrusted-comment <text>  Override the untrusted comment.
--force                     Overwrite an existing .minisig.
--no-verify                 Skip post-sign verification.
--dry-run                   Print the plan; sign nothing.
--keychain-service <svc>    Keychain service name (default: ax-minisign).
--keychain-account <acct>   Keychain account name (default: ax-release).
```

By default each trusted comment includes the artifact basename, SHA-256 digest,
and a UTC signing timestamp:

```text
ax-engine artifact ax-engine-v6.4.5-macos-arm64.tar.gz sha256=<digest> signed=2026-06-16T12:00:00Z
```

## Verify an artifact

Run this example from a trusted checkout with the legacy archive and signature in the current directory.

```bash
minisign -V \
  -p docs/ax-minisign.pub \
  -m ax-engine-v6.4.5-macos-arm64.tar.gz \
  -x ax-engine-v6.4.5-macos-arm64.tar.gz.minisig
```

## macOS Keychain for local signing

For local release recovery on macOS, keep the encrypted minisign secret key on
disk with mode `600` and store only its passphrase in Apple Keychain:

```bash
security add-generic-password -U \
  -a ax-release \
  -s ax-minisign \
  -w
```

When stdin is an interactive terminal, `scripts/minisign-artifact.sh` reads
that Keychain item automatically if `AX_MINISIGN_PASSWORD` is not set. The
password resolution order is:

```text
AX_MINISIGN_PASSWORD  >  macOS Keychain (terminal only)  >  fail closed
```

Override the lookup names with `AX_MINISIGN_KEYCHAIN_SERVICE` /
`AX_MINISIGN_KEYCHAIN_ACCOUNT` or the matching flags. Non-interactive release
automation must provide `AX_MINISIGN_PASSWORD`; neither `security` nor
`minisign` inherits stdin to open a prompt.

## CI secrets

When signing in CI, provide the key and passphrase as repository secrets (names
match the `AX_MINISIGN_*` environment variables used by the helper):

```text
AX_MINISIGN_SECRET_KEY          path or contents of the minisign secret key
AX_MINISIGN_PASSWORD            passphrase that unlocks the key
AX_MINISIGN_PINNED_PUBLIC_KEY   expected public key (fail-closed pin)
```

## Scope

This minisign signature is separate from platform code signing and notarization.
It proves artifact integrity against the published minisign public key; it does
not replace Apple Developer ID signing/notarization. See `scripts/README.md` for
the `publish-github-release.sh --sign-identity` release path.
