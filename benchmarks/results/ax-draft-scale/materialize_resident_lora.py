"""Reconstruct the hash-bound MXFP4 resident model for native AX benchmarks."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_header(stream):
    size = struct.unpack("<Q", stream.read(8))[0]
    records = json.loads(stream.read(size))
    records.pop("__metadata__", None)
    return size + 8, records


def apply_fitted_tensors(model, patch, result):
    shutil.copyfile(model, result)
    with patch.open("rb") as source, result.open("r+b") as target:
        src_start, patches = tensor_header(source)
        dst_start, tensors = tensor_header(target)
        for name, update in patches.items():
            original = tensors[name]
            begin, end = update["data_offsets"]
            dst_begin, dst_end = original["data_offsets"]
            if (
                end - begin != dst_end - dst_begin
                or update["shape"] != original["shape"]
                or update["dtype"] != original["dtype"]
            ):
                raise ValueError(f"Incompatible quantized tensor {name}")
            source.seek(src_start + begin)
            target.seek(dst_start + dst_begin)
            target.write(source.read(end - begin))


def materialize(base, checkpoint, output):
    base = base.resolve()
    binding = json.loads((checkpoint / "binding.json").read_text())
    patch = checkpoint / "fitted-layers.safetensors"
    model = base / "model.safetensors"
    if digest(model) != binding["base_sha256"] or digest(patch) != binding["fitted_tensors_sha256"]:
        raise ValueError("The base model or trained tensors differ from the bound checkpoint")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        pack = Path(staging) / "pack"
        pack.mkdir()
        result = pack / model.name
        apply_fitted_tensors(model, patch, result)
        if digest(result) != binding["fitted_pack_sha256"]:
            raise ValueError("Reconstructed model differs from the tested fitted model")
        for asset in base.iterdir():
            if asset.is_file() and asset.name != model.name:
                (pack / asset.name).symlink_to(asset)
        shutil.copyfile(checkpoint / "binding.json", pack / "ax-resident-lora-binding.json")
        os.rename(pack, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    materialize(args.base, args.checkpoint, args.output)
