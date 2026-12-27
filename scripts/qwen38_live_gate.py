"""Execute the primary SKU gates and preserve failing evidence (no weight download)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def validate_host(host: dict) -> None:
    if (host.get('system'), host.get('arch'), host.get('chip'), host.get('memory_bytes')) != (
        'Darwin', 'arm64', 'Apple M5 Pro', 64 * 1024**3
    ) or host.get('model') != 'Mac17,16':
        raise ValueError('qualification requires Mac Mini M5 Pro 64G RAM')


def validate_cells(cells: list[dict]) -> None:
    if len(cells) != 2 or {c.get('mode') for c in cells} != {'direct', 'mtp'}:
        raise ValueError('exactly one direct and one MTP result are required')
    for cell in cells:
        validate_cell(cell, expect_mtp=cell['mode'] == 'mtp')


def validate_cell(cell: dict, *, expect_mtp: bool) -> None:
    if (cell.get('status') != 'ok' or cell.get('surface_passed') is not True
            or cell.get('qa_items', 0) < 32 or cell.get('qa_hard_passed') != cell.get('qa_items')):
        raise ValueError('QA failed, skipped, partial, incomplete, or missing surface evidence')
    draft, verify = cell.get('mtp_draft_tokens', 0), cell.get('mtp_verify_tokens', 0)
    if (expect_mtp and (draft <= 0 or verify <= 0)) or (
        not expect_mtp and (draft != 0 or verify != 0)
    ):
        raise ValueError('server telemetry does not prove the requested route')


def validate_greedy_probe(response: dict, mode: str) -> None:
    tokens = response.get("output_tokens")
    if (response.get("status") != "finished"
            or response.get("prompt_tokens") != list(range(1, 17))
            or not isinstance(tokens, list) or len(tokens) != 64
            or any(type(token) is not int or token < 0 for token in tokens)):
        raise ValueError(f"{mode} greedy probe is missing, failed, or incomplete")


def validate_default_route(cell: dict, response: dict) -> None:
    if cell.get('mode') != 'ngram':
        raise ValueError('default launch must preserve the normal acceleration policy')
    validate_cell(cell, expect_mtp=False)
    validate_greedy_probe(response, 'default')
    mtp = (response.get('performance') or {}).get('mtp') or {}
    if (mtp.get('requested') is not False or mtp.get('active') is not False
            or any(mtp.get(key) != 0 for key in (
                'direct_fallback_steps', 'draft_tokens', 'accepted_tokens', 'decode_steps'))):
        raise ValueError('default launch must not request or activate unpromoted MTP')


def validate_explicit_mtp_route(response: dict) -> None:
    validate_greedy_probe(response, 'mtp')
    mtp = (response.get('performance') or {}).get('mtp') or {}
    if (mtp.get('requested') is not True or mtp.get('active') is not True
            or mtp.get('direct_fallback_steps') != 0):
        raise ValueError('explicit MTP must be active with zero direct fallback steps')


def validate_paired_greedy(direct: dict, mtp: dict) -> dict:
    """Require complete probes; disclose cross-route differences without promotion."""
    for mode, response in (("direct", direct), ("mtp", mtp)):
        validate_greedy_probe(response, mode)
    differences = [
        {"index": index, "direct_token": left, "mtp_token": right}
        for index, (left, right) in enumerate(zip(direct["output_tokens"], mtp["output_tokens"]))
        if left != right
    ]
    return {"matched": not differences, "prompt_tokens": 16, "output_tokens": 64,
            "classification": "diagnostic_only", "release_blocking": False,
            "first_divergence": differences[0]["index"] if differences else None,
            "divergence_count": len(differences), "differences": differences,
            # The HTTP token probe does not capture either route's full logits.
            "logit_margins": None,
            "scope": "One paired raw-token diagnostic; not MTP-S, MTP-P or MTP-D certification"}


def run_live(args, contract: dict, repo: Path) -> int:
    import run_qa_matrix as matrix

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {'schema': 4, 'status': 'failed', 'contract': contract, 'cells': [],
              'scope': 'Primary SKU product-health qualification; not MTP certification',
              'mtp_certification': {gate: 'not_assessed' for gate in ('MTP-S', 'MTP-P', 'MTP-D')}}
    try:
        def capture(command: list[str]) -> str:
            return subprocess.check_output(command, text=True, cwd=repo, timeout=30).strip()

        host = {'system': platform.system(), 'arch': platform.machine()}
        for key, name in [('chip', 'machdep.cpu.brand_string'), ('model', 'hw.model'),
                          ('memory_bytes', 'hw.memsize')]:
            value = capture(['/usr/sbin/sysctl', '-n', name])
            host[key] = int(value) if key == 'memory_bytes' else value
        host['os'] = capture(['/usr/bin/sw_vers', '-productVersion'])
        validate_host(host)
        result['host'] = {'class': contract['host_class'], 'os': host['os']}
        commit = capture(['git', 'rev-parse', 'HEAD'])
        if capture(['git', 'status', '--porcelain', '--untracked-files=normal']):
            raise ValueError('qualification source checkout is not clean')
        result['source_commit'] = commit
        if Path(matrix.__file__).resolve() != repo / 'scripts/run_qa_matrix.py':
            raise ValueError('QA harness did not load from the checked source tree')
        manifest = json.loads(args.build_manifest.read_text())
        if manifest.get('source_commit') != commit or manifest.get('dirty') is not False:
            raise ValueError('build manifest must match the clean source commit')
        result['build_manifest'] = manifest
        result['build_manifest_sha256'] = digest(args.build_manifest)
        for key, path in [('server', args.server_bin), ('bench', args.bench_bin), ('wheel', args.wheel), ('cli', args.cli)]:
            if digest(path) != manifest.get(key + '_sha256'):
                raise ValueError(f'{key} does not match build manifest')
        overrides = sorted(k for k in os.environ if k.startswith(('AX_', 'DYLD_', 'MLX_', 'MTL_', 'METAL_', 'PYTHONPATH')))
        result['runtime_overrides'] = overrides
        if overrides:
            raise ValueError('release qualification requires product defaults; unset AX_/DYLD_ overrides')
        import ax_engine
        import ax_engine._ax_engine
        package = Path(ax_engine.__file__).resolve().parent
        if args.server_bin.resolve() != package / '_bin/ax-engine-server' or args.bench_bin.resolve() != package / '_bin/ax-engine-bench':
            raise ValueError('executables are not from the installed Python package')
        if args.cli.absolute().parent != Path(sys.executable).absolute().parent:
            raise ValueError('CLI must belong to the current isolated Python environment')
        with zipfile.ZipFile(args.wheel) as wheel:
            for name in wheel.namelist():
                if name.startswith('ax_engine/') and not name.endswith('/'):
                    installed = package.parent / name
                    with wheel.open(name) as stream:
                        expected = hashlib.file_digest(stream, 'sha256').hexdigest()
                    if digest(installed) != expected:
                        raise ValueError(f'installed wheel member differs: {name}')
        result['installed_package'] = str(package)
        result['bundled_runtime_environment'] = {k: v for k, v in os.environ.items() if k == 'AX_ENGINE_METAL_BUILD_DIR'}
        if manifest.get('model_revision') != contract['revision']:
            raise ValueError('model revision mismatch')
        if not contract.get('model_manifest_sha256'):
            raise ValueError('MXFP4 release inventory binding pending; retired 6-bit inventory cannot qualify this pack')
        files = manifest.get('model_files', {})
        canonical = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
        if hashlib.sha256(canonical).hexdigest() != contract['model_manifest_sha256']:
            raise ValueError('model hashes differ from the source-pinned inventory')
        if not files or not any(name.endswith('.safetensors') for name in files):
            raise ValueError('model manifest must include checkpoint weights')
        actual_files = {str(p.relative_to(args.model_dir)) for p in args.model_dir.rglob('*') if p.is_file()}
        if actual_files != set(files):
            raise ValueError('model file inventory mismatch')
        for name, expected in files.items():
            path = args.model_dir / name
            if not path.resolve().is_relative_to(args.model_dir.resolve()) or digest(path) != expected:
                raise ValueError(f'model file hash mismatch: {name}')
        with (out / 'doctor.stdout.json').open('w') as stdout, (out / 'doctor.stderr.log').open('w') as stderr:
            doctor = subprocess.run(
                [str(args.cli), 'doctor', '--mlx-model-artifacts-dir', str(args.model_dir), '--json'],
                stdout=stdout, stderr=stderr, timeout=180, cwd=repo,
            )
        report = json.loads((out / 'doctor.stdout.json').read_text())
        if doctor.returncode or report.get('result') != 'ready' or 'model_checks' not in report.get('ready_for', []):
            raise ValueError('doctor did not confirm model readiness')
        # Explicit wheel executables, never an incidental development build.
        os.environ['QA_BENCH_BIN'] = str(args.bench_bin)
        os.environ['AX_ALLOW_UNSUPPORTED_HOST'] = '0'
        result['enforced_environment'] = {'AX_ALLOW_UNSUPPORTED_HOST': '0', 'QA_BENCH_BIN': str(args.bench_bin)}
        # The ngram cell uses the normal launch with no acceleration flags.
        # Explicit direct/required-MTP cells alone cannot prove the product default.
        default = matrix.run_cell(
            matrix.Cell('ngram', 'qwen3.8-27b', args.model_dir), repo=repo, scratch=out,
            server_bin=args.server_bin, host='127.0.0.1', port=args.port,
            seed=20260917, sample=16, timeout=180, ready_max=420,
            run_surface=True, streams='both', verify_live_route=True,
        )
        result['default_route'] = asdict(default)
        result['default_route_artifacts'] = {
            path.name: digest(path) for path in (
                out / 'server-route-ngram-qwen3.8-27b.json',
                out / 'server-route-request-ngram-qwen3.8-27b.json',
            )
        }
        validate_default_route(result['default_route'], json.loads(
            (out / 'server-route-ngram-qwen3.8-27b.json').read_text()))
        for mode in ('direct', 'mtp'):
            cell = matrix.run_cell(
                matrix.Cell(mode, 'qwen3.8-27b', args.model_dir), repo=repo, scratch=out,
                server_bin=args.server_bin, host='127.0.0.1', port=args.port,
                seed=20260917, sample=16, timeout=180, ready_max=420,
                run_surface=True, streams='both', verify_live_route=True,
            )
            result['cells'].append(asdict(cell))
            (out / 'qualification.json').write_text(json.dumps(result, default=str, indent=2) + '\n')
        result['paired_greedy_artifacts'] = {
            path.name: digest(path)
            for mode in ('direct', 'mtp')
            for path in (out / f'server-route-{mode}-qwen3.8-27b.json',
                         out / f'server-route-request-{mode}-qwen3.8-27b.json')
        }
        validate_cells(result['cells'])
        validate_explicit_mtp_route(json.loads(
            (out / 'server-route-mtp-qwen3.8-27b.json').read_text()))
        result['paired_greedy'] = validate_paired_greedy(
            json.loads((out / 'server-route-direct-qwen3.8-27b.json').read_text()),
            json.loads((out / 'server-route-mtp-qwen3.8-27b.json').read_text()),
        )
        result['status'] = 'passed'
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        (out / 'qualification.json').write_text(json.dumps(result, default=str, indent=2) + '\n')
    print(json.dumps(result, default=str, indent=2))
    return 0 if result['status'] == 'passed' else 1
