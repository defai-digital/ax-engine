"""Generate the draft-only test vector using PyTorch CPU and the pinned local BF16 file.

The three prompt rows, five tap tensors, anchor/mask embeddings, and 32-row output
head are synthetic. No target checkpoint or network access is needed.
"""

import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

DIGEST = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"


def grid(rows, cols, seed):
    index = torch.arange(rows * cols).reshape(rows, cols)
    values = (index * (seed * 2 + 1) + index // 19 + seed * 73) % 251 - 125
    return (values.float() / 256).bfloat16()


def rotate(x, offset):
    half = x.shape[-1] // 2
    frequency = 1e7 ** (-torch.arange(half).float() / half)
    angle = torch.outer(torch.arange(offset, offset + x.shape[0]).float(), frequency)[:, None]
    left, right = x.float().chunk(2, -1)
    return torch.cat(
        [left * angle.cos() - right * angle.sin(), right * angle.cos() + left * angle.sin()],
        dim=-1,
    ).bfloat16()


def reference(directory):
    path = directory / "model.safetensors"
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != DIGEST:
            raise ValueError("unexpected drafter SHA-256")
    weights = load_file(str(path), device="cpu")

    def linear(x, name):
        return F.linear(x.float(), weights[name + ".weight"].float()).bfloat16()

    def norm(x, name):
        unit = F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6)
        return (unit * weights[name + ".weight"].float()).bfloat16()

    def convolve(x, name, dynamic, side):
        base = weights[name + ".base_kernel"][side].float()
        gains = base + dynamic[:, side].repeat_interleave(16, -1)
        previous = F.pad(x[:-1], (0, 0, 1, 0))
        return (gains[:, 0] * x.float() + gains[:, 1] * previous.float()).bfloat16()

    def prepare(x, name):
        dynamic = linear(x, name + ".kernel_projection").reshape(8, 2, 2, 128).float()
        return convolve(x, name, dynamic, 0), dynamic

    context = norm(
        linear(torch.cat([grid(3, 2048, i) for i in range(1, 6)], 1), "fc"), "hidden_norm"
    )
    x = torch.cat([grid(1, 2048, 11), grid(1, 2048, 13).expand(7, -1)])
    mask = torch.arange(11)[None, :] <= torch.arange(3, 11)[:, None]
    for index in range(5):
        layer = f"layers.{index}."
        attention = layer + "self_attn."
        h, dynamic = prepare(norm(x, layer + "input_layernorm"), layer + "attention_conv")
        q = rotate(
            norm(linear(h, attention + "q_proj").reshape(8, 16, 128), attention + "q_norm"), 3
        )
        source = torch.cat([context, h])
        k = rotate(
            norm(linear(source, attention + "k_proj").reshape(11, 2, 128), attention + "k_norm"), 0
        )
        v = linear(source, attention + "v_proj").reshape(11, 2, 128)
        attended = F.scaled_dot_product_attention(
            q.transpose(0, 1).float(),
            k.repeat_interleave(8, 1).transpose(0, 1).float(),
            v.repeat_interleave(8, 1).transpose(0, 1).float(),
            attn_mask=mask,
        ).bfloat16()
        projected = linear(attended.transpose(0, 1).reshape(8, 2048), attention + "o_proj")
        x = x + convolve(projected, layer + "attention_conv", dynamic, 1)
        h, dynamic = prepare(norm(x, layer + "post_attention_layernorm"), layer + "mlp_conv")
        gate = F.silu(linear(h, layer + "mlp.gate_proj").float())
        up = linear(h, layer + "mlp.up_proj")
        down = linear((gate * up.float()).bfloat16(), layer + "mlp.down_proj")
        x = x + convolve(down, layer + "mlp_conv", dynamic, 1)

    hidden = norm(x, "norm")[1:]
    scores = F.linear(hidden.float(), grid(32, 2048, 23).float()).bfloat16().float()
    projected = linear(hidden, "candidate_selector.hidden_projection")
    predecessors = weights["candidate_selector.predecessor_codebook"]
    successors = weights["candidate_selector.successor_codebook"]
    previous = 9
    ids = []
    for slot, row in enumerate(scores):
        unary, candidates = row.topk(16)
        query = (predecessors[previous] * projected[slot]).float()
        edges = (successors[candidates].float() @ query).bfloat16()
        previous = int(candidates[(unary + edges).argmax()])
        ids.append(previous)
    return {"weights_sha256": DIGEST, "anchor": 9, "proposals": ids}


if __name__ == "__main__":
    torch.set_num_threads(4)
    print(json.dumps(reference(Path(sys.argv[1])), indent=2))
