#!/usr/bin/env python3
"""Run one high-reasoning user turn with the pinned Qwen4 tokenizer and optional still image."""

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path

import regex


def pinned_bytes(path, *digests):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() not in digests:
        raise ValueError(f"unexpected Qwen4 tokenizer artifact: {path.name}")
    return data


class Qwen4Tokenizer:
    def __init__(self, root):
        config = json.loads(
            pinned_bytes(
                root / "tokenizer_config.json",
                "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
                # Official tokenizer-compat config used by MLX packs.
                "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
            )
        )
        ranks = pinned_bytes(
            root / "tiktoken.model",
            "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
        )
        self.pattern = regex.compile(config["pretokenize_regex"])
        self.ranks = {
            base64.b64decode(token): int(rank)
            for token, rank in (line.split() for line in ranks.splitlines())
        }
        self.tokens = {rank: token for token, rank in self.ranks.items()}
        for rank, special in config["added_tokens_decoder"].items():
            self.tokens[int(rank)] = special["content"].encode()

    def ordinary(self, text):
        # The Qwen4 protocol encodes each content span as ordinary BPE,
        # including literal special-token spellings inside user input.
        ids = []
        for match in self.pattern.finditer(text):
            piece = match.group().encode()
            if piece in self.ranks:
                ids.append(self.ranks[piece])
                continue
            parts = [bytes([byte]) for byte in piece]
            while len(parts) > 1:
                candidates = (
                    (self.ranks[pair], i)
                    for i, (a, b) in enumerate(zip(parts, parts[1:]))
                    if (pair := a + b) in self.ranks
                )
                best = min(candidates, default=None)
                if best is None:
                    break
                i = best[1]
                parts[i : i + 2] = [parts[i] + parts[i + 1]]
            ids.extend(self.ranks[part] for part in parts)
        return ids

    def decode(self, ids):
        return b"".join(self.tokens[i] for i in ids).decode(errors="replace")


def image_input(path, start):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        w, h = image.size
        if w % 32 or h % 32 or not 65536 <= w * h <= 262144 or image.n_frames != 1:
            raise ValueError(
                "use one still image with edges divisible by 32 and 65536..262144 pixels"
            )
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    rgb = (rgb / 255.0 - 0.5) / 0.5
    # Merge group, patch within group, channel, temporal copy, pixel.
    patches = rgb.reshape(h // 32, 2, 16, w // 32, 2, 16, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    patches = np.repeat(patches.reshape(-1, 3, 1, 16, 16), 2, axis=2)
    return dict(
        placeholder_index=start,
        soft_token_count=w * h // 1024,
        width=w,
        height=h,
        num_patches=w * h // 256,
        patch_dim=1536,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        patches=patches.ravel().tolist(),
    )


def request(tokenizer, prompt, image, limit):
    if not prompt or len(prompt.encode()) > 4096 or not 1 <= limit <= 128:
        raise ValueError("require 1..4096 prompt bytes and 1..128 new tokens")
    # Each role header is an ordinary span. Protocol delimiters are explicit IDs.
    ids = [
        248045,
        *tokenizer.ordinary("system\nReasoning effort is set to high."),
        248046,
        198,
        248045,
        *tokenizer.ordinary("user\n"),
    ]
    images = []
    if image:
        media = image_input(image, len(ids) + 1)
        images.append(media)
        ids.extend([248053, *([248056] * media["soft_token_count"]), 248054])
    ids.extend([*tokenizer.ordinary(prompt), 248046, 198, 248045, 74455, 198, 248068])
    if len(ids) + limit > 512:
        raise ValueError("encoded prompt and generation exceed 512 tokens")
    return dict(token_ids=ids, max_new_tokens=limit, media=dict(images=images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--tokenizer-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--image", type=Path)
    mode.add_argument("--dflash2", type=Path, metavar="DRAFT_DIR",
                      help="use the pinned experimental RadixArk BF16 drafter for text")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--encode-only", action="store_true")
    parser.add_argument("--engine", default="qwen4_35b_infer")
    args = parser.parse_args()
    tokenizer = Qwen4Tokenizer(args.tokenizer_dir or args.model)
    payload = json.dumps(request(tokenizer, args.prompt, args.image, args.max_new_tokens))
    if args.encode_only:
        print(payload)
        return
    command = [args.engine, str(args.model)]
    if args.dflash2 is not None:
        command.extend(["--dflash2", str(args.dflash2)])
    output = subprocess.run(command, input=payload, text=True, stdout=subprocess.PIPE, check=True)
    result = json.loads(output.stdout)
    print(tokenizer.decode(result["token_ids"]))


if __name__ == "__main__":
    main()
