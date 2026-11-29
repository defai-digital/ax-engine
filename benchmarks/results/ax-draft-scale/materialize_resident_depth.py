"""Export a four-block depth fold as a standalone, physically smaller MLX resident pack."""

import argparse
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import mlx.core as mx
from materialize_resident_lora import digest, tensor_header

BLOCK = re.compile(r"(language_model\.model\.layers\.)(\d+)(\..+)")
ASSETS = (
    "LICENSE",
    "NOTICE",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "mtp.safetensors",
    "mtplx_runtime.json",
    "axquant_mtp_sidecar_manifest.json",
    "vision.safetensors",
    "axquant_vision_sidecar_manifest.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def materialize(base, fold, output):
    binding = json.loads((fold / "folded-depth.json").read_text())
    model = base / "model.safetensors"
    patch = fold / "folded-down.safetensors"
    if digest(model) != binding["teacher_sha256"] or digest(patch) != binding["weights_sha256"]:
        raise ValueError("The resident or the fold differs from its bound checkpoint")
    start = binding["start"]
    if start not in (4, 8, 12, 16, 20) or binding["count"] != 4:
        raise ValueError("Expected a complete four-block group with a preceding projection")
    removed = range(start, start + 4)

    def rename(name):
        m = BLOCK.fullmatch(name)
        if m is None:
            return name
        old = int(m[2])
        if not 0 <= old < 24:
            raise ValueError(f"Unexpected resident layer {old}")
        if old in removed:
            return None
        return f"{m[1]}{old if old < start else old - 4}{m[3]}"

    def remap(table):
        return {new: value for name, value in table.items() if (new := rename(name)) is not None}

    config = json.loads((base / "config.json").read_text())
    native = json.loads((base / "model-manifest.json").read_text())
    index = json.loads((base / "model.safetensors.index.json").read_text())
    text_config = config["text_config"]
    cadence = (["linear_attention"] * 3 + ["full_attention"]) * 6
    if (
        text_config["layer_types"] != cadence
        or native["layer_types"] != cadence
        or text_config["num_hidden_layers"] != 24
        or native["layer_count"] != 24
        or native["hidden_size"] != 1024
        or native["intermediate_size"] != 3584
        or text_config.get("mlp_only_layers")
        or native.get("kv_cache_quantization")
    ):
        raise ValueError("Unexpected source architecture or per-layer cache settings")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        pack = Path(stage) / "pack"
        pack.mkdir()
        weights = remap(mx.load(str(model)))
        changes = mx.load(str(patch))
        if set(changes) != {"down.weight", "down.scales"}:
            raise ValueError("Expected one folded quantized down projection")
        for key, tensor in changes.items():
            name = f"language_model.model.layers.{start - 1}.mlp.down_proj.{key.split('.')[1]}"
            base_tensor = weights[name]
            if tensor.shape != base_tensor.shape or tensor.dtype != base_tensor.dtype:
                raise ValueError(f"Incompatible replacement for {name}")
            weights[name] = tensor
        packed_model = pack / model.name
        mx.save_safetensors(str(packed_model), weights, metadata={"format": "mlx"})
        for asset in ASSETS:
            source = base / asset
            if source.is_file():
                shutil.copy2(source, pack / asset)
        kept_types = [kind for i, kind in enumerate(cadence) if i not in removed]
        text_config.update(num_hidden_layers=20, layer_types=kept_types)
        for key in ("quantization_config", "quantization"):
            config[key] = remap(config[key])
        write_json(pack / "config.json", config)

        # Native tensor offsets are absolute in the shard. Keep the original semantic
        # roles and quantization settings while replacing offsets from the new header.
        with packed_model.open("rb") as stream:
            payload, header = tensor_header(stream)
        specs = []
        for old in native["tensors"]:
            new = rename(old["name"])
            if new is None:
                continue
            spec = dict(old, name=new)
            if spec["file"] == model.name:
                record = header[new]
                begin, end = record["data_offsets"]
                if record["shape"] != spec["shape"] or end - begin != spec["length_bytes"]:
                    raise ValueError(f"Native tensor descriptor mismatch for {new}")
                spec["offset_bytes"] = payload + begin
                if "layer_index" in spec:
                    layer = int(BLOCK.fullmatch(new)[2])
                    spec["layer_index"] = layer
            specs.append(spec)
        native.update(layer_count=20, layer_types=kept_types, tensors=specs)
        write_json(pack / "model-manifest.json", native)
        mapping = remap(index["weight_map"])
        total_size = 0
        for shard in set(mapping.values()):
            with (pack / shard).open("rb") as stream:
                _, records = tensor_header(stream)
            names = {name for name, file in mapping.items() if file == shard}
            if names != records.keys():
                raise ValueError(f"Shard index differs from {shard}")
            total_size += sum(
                rec["data_offsets"][1] - rec["data_offsets"][0] for rec in records.values()
            )
        write_json(
            pack / "model.safetensors.index.json",
            {"metadata": {"total_size": total_size}, "weight_map": mapping},
        )
        write_json(
            pack / "ax-resident-depth.json",
            {**binding, "materialized_sha256": digest(packed_model)},
        )
        os.rename(pack, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "fold", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    materialize(args.base, args.fold, args.output)
