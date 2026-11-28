"""Screen the resident model's built-in MTP tail on canonical continuations."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from train_block_continuation import EOS_IDS, first_eos_end


class MtpTail:
    def __init__(self, model, weight_path):
        self.args = model.args
        self.embed = model.model.embed_tokens
        self.weights = {
            k.removeprefix("mtp.").removesuffix(".weight"): v.astype(mx.float16)
            for k, v in mx.load(str(weight_path)).items()
        }
        raw_norms = (
            "pre_fc_norm_embedding",
            "pre_fc_norm_hidden",
            "norm",
            "layers.0.input_layernorm",
            "layers.0.post_attention_layernorm",
            "layers.0.self_attn.q_norm",
            "layers.0.self_attn.k_norm",
        )
        for name in raw_norms:
            self.weights[name] = self.weights[name] + 1
        mx.eval(self.weights)

    def linear(self, x, name):
        return x @ self.weights[name].T

    def norm(self, x, name):
        return mx.fast.rms_norm(x, self.weights[name], self.args.rms_norm_eps)

    def rope(self, x, offset):
        return mx.fast.rope(
            x,
            int(self.args.head_dim * self.args.partial_rotary_factor),
            traditional=False,
            base=self.args.rope_theta,
            scale=1,
            offset=offset,
        )

    def project(self, hidden, tokens, position):
        embed = self.norm(self.embed(tokens).astype(mx.float16), "pre_fc_norm_embedding")
        hidden = self.norm(hidden, "pre_fc_norm_hidden")
        residual = self.linear(mx.concatenate([embed, hidden], axis=-1), "fc")
        batch, length, _ = residual.shape
        args = self.args
        x = self.norm(residual, "layers.0.input_layernorm")
        prefix = "layers.0.self_attn."
        shape = (batch, length, args.num_key_value_heads, args.head_dim)
        qg = self.linear(x, prefix + "q_proj").reshape(
            batch, length, args.num_attention_heads, 2 * args.head_dim
        )
        q, gate = mx.split(qg, 2, axis=-1)
        q = self.norm(q, prefix + "q_norm").transpose(0, 2, 1, 3)
        k = self.norm(self.linear(x, prefix + "k_proj").reshape(shape), prefix + "k_norm")
        v = self.linear(x, prefix + "v_proj").reshape(shape)
        return (
            residual,
            gate.reshape(batch, length, -1),
            self.rope(q, position),
            self.rope(k.transpose(0, 2, 1, 3), position),
            v.transpose(0, 2, 1, 3),
        )

    def finish(self, residual, gate, q, k, v, mask):
        batch, length, _ = residual.shape
        attn = (
            mx.fast.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=self.args.head_dim**-0.5,
                mask=mask,
            )
            .transpose(0, 2, 1, 3)
            .reshape(batch, length, -1)
        )
        x = residual + self.linear(attn * mx.sigmoid(gate), "layers.0.self_attn.o_proj")
        normed = self.norm(x, "layers.0.post_attention_layernorm")
        gate = self.linear(normed, "layers.0.mlp.gate_proj")
        up = self.linear(normed, "layers.0.mlp.up_proj")
        x = x + self.linear(nn.silu(gate) * up, "layers.0.mlp.down_proj")
        return self.norm(x, "norm")

    def teacher(self, hidden, next_tokens):
        r, g, q, k, v = self.project(hidden, next_tokens, 0)
        return self.finish(r, g, q, k, v, "causal"), k, v

    def window(self, projections, window):
        r, g, q, k, v = projections
        positions = mx.arange(q.shape[2])
        distance = positions[:, None] - positions[None, :]
        return self.finish(r, g, q, k, v, (distance >= 0) & (distance < window))

    def chain(self, hidden, next_tokens, positions, cache_k, cache_v):
        r, g, q, k, v = self.project(hidden, next_tokens, positions + 1)
        batch = hidden.shape[0]
        limit = cache_k.shape[2]
        past_k = mx.broadcast_to(cache_k, (batch, *cache_k.shape[1:]))
        past_v = mx.broadcast_to(cache_v, (batch, *cache_v.shape[1:]))
        key_positions = mx.arange(limit)[None, :]
        mask = mx.concatenate(
            [key_positions <= positions[:, None], mx.ones((batch, 1), dtype=mx.bool_)], axis=-1
        )[:, None, None, :]
        return self.finish(
            r,
            g,
            q,
            mx.concatenate([past_k, k], axis=2),
            mx.concatenate([past_v, v], axis=2),
            mask,
        )


def quantized_head(embed):
    dense = mx.dequantize(
        embed.weight,
        embed.scales,
        embed.biases,
        group_size=embed.group_size,
        bits=embed.bits,
    ).astype(mx.float16)
    weight, scales, biases = mx.quantize(dense, group_size=64, bits=6)
    mx.eval(weight, scales, biases)

    def head(x):
        return mx.quantized_matmul(x, weight, scales, biases, transpose=True, group_size=64, bits=6)

    return head


def picks(head, x):
    flat = x.reshape(-1, x.shape[-1])
    if len(flat) == 0:
        return np.empty(0, dtype=np.uint32)
    return np.concatenate(
        [np.asarray(mx.argmax(head(flat[i : i + 32]), axis=-1)) for i in range(0, len(flat), 32)]
    )


def cases(root, model, mtp, head):
    prompts = {
        row["id"]: row["input_ids"]
        for row in map(json.loads, (root / "prompts.jsonl").read_text().splitlines())
    }
    sequences = map(json.loads, (root / "sequences.jsonl").read_text().splitlines())
    # A is a backbone proposal and M is an MTP proposal. Numeric suffixes
    # cap attention history for the final MTP step, including its own row.
    counters = {
        arm: [0] * 3
        for arm in ("AAA", "AAM", "AMA", "AMM", "AAM1", "AAM2", "AAM4", "AAM8", "AAM16")
    }
    round_counts = dict.fromkeys(counters, 0)
    accept_counts = dict.fromkeys(counters, 0)
    positions = 0
    times = []
    for row in sequences:
        prompt = prompts[row["id"]]
        gold = row["tokens"][: first_eos_end(row["tokens"])]
        source = mx.array([prompt + gold], dtype=mx.int32)
        hidden = model.model(source[:, :-1]).astype(mx.float16)
        first_hidden = hidden[:, len(prompt) :]
        first_pick = picks(head, first_hidden)
        first = first_pick == gold[1:]
        mtp_hidden, k, v = mtp.teacher(hidden, source[:, 1:])
        one = picks(head, mtp_hidden[:, len(prompt) : -1]) == gold[2:]
        num_chain = len(gold) - 3
        again = []
        for i in range(0, num_chain, 16):
            stop = min(num_chain, i + 16)
            origin = len(prompt) + i
            tail = mtp.chain(
                mtp_hidden[0, origin : len(prompt) + stop][:, None, :],
                source[0, origin + 2 : len(prompt) + stop + 2][:, None],
                mx.arange(origin, len(prompt) + stop, dtype=mx.int32),
                k,
                v,
            )
            again.extend(picks(head, tail))
        two = np.array(again, dtype=np.int32) == gold[3:]
        n = len(first)
        positions += n
        rows = {
            "AAA": (first, first[:-1] & first[1:], first[:-2] & first[1:-1] & first[2:]),
            "AAM": (first, first[:-1] & first[1:], first[:-2] & first[1:-1] & one[1:]),
            "AMA": (first, first[:-1] & one, first[:-2] & one[:-1] & first[2:]),
            "AMM": (first, first[:-1] & one, first[:-2] & one[:-1] & two),
        }
        projections = mtp.project(hidden, source[:, 1:], 0)
        for window in (1, 2, 4, 8, 16):
            prediction = picks(head, mtp.window(projections, window)[:, len(prompt) + 1 : -1])
            rows[f"AAM{window}"] = (
                first,
                first[:-1] & first[1:],
                first[:-2] & first[1:-1] & (prediction == gold[3:]),
            )
        for arm, hits in rows.items():
            for j, hit in enumerate(hits):
                counters[arm][j] += int(hit.sum())
            i = accepted = rounds = 0
            while i < n:
                maximum = min(len(hits), n - i - 1)
                prefix = sum(
                    bool(h[i]) and gold[i + depth + 1] not in EOS_IDS
                    for depth, h in enumerate(hits[:maximum])
                )
                accepted += prefix
                rounds += 1
                i += prefix + 1
            round_counts[arm] += rounds
            accept_counts[arm] += accepted
        if not times:
            x = first_hidden[:, :1, :]
            position = mx.array([len(prompt)], dtype=mx.int32)
            token = source[:, len(prompt) + 1 : len(prompt) + 2]
            mx.eval(x, token, position)
            for i in range(48):
                started = perf_counter_ns()
                r, g, q, local_k, local_v = mtp.project(x, token, position)
                result = mtp.finish(r, g, q, local_k, local_v, None)
                mx.eval(mx.argmax(head(result), axis=-1))
                if i >= 8:
                    times.append((perf_counter_ns() - started) / 1e6)
    return {
        "positions": positions,
        "arms": {
            arm: {"prefix_hits": value, "rounds": round_counts[arm], "accepted": accept_counts[arm]}
            for arm, value in counters.items()
        },
        "one_tail_step_ms": median(times),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("capture_root", type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    model = load(str(args.pack))[0].language_model
    mtp = MtpTail(model, args.pack / "mtp.safetensors")
    head = quantized_head(model.model.embed_tokens)
    print(
        json.dumps(
            {
                cohort: cases(args.capture_root / f"{cohort}-src", model, mtp, head)
                for cohort in ("fresh", "later")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
