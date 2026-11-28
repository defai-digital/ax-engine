#!/usr/bin/env python3
"""Train the AX block drafter from AX Engine's greedy teacher recordings."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F


class AxDraft(nn.Module):
    """Parallel future queries with a low-rank, parent-dependent token score."""

    def __init__(self, hidden, width, depth, vocab, rank, feature_blocks=1, depth_adapter=False):
        super().__init__()
        self.feature_blocks = feature_blocks
        self.context = nn.Linear(hidden, width, bias=False)
        self.anchor = nn.Embedding(vocab + 1, width, padding_idx=vocab)
        self.mix = nn.Linear(width, width)
        self.depth = nn.Parameter(torch.empty(depth, width))
        nn.init.normal_(self.depth, std=0.02)
        self.output = nn.Linear(width, vocab)
        self.parent = nn.Embedding(vocab, rank)
        self.child = nn.Parameter(torch.zeros(vocab, rank))
        self.rank_scale = rank**-0.5
        self.depth_adapter = depth_adapter
        if depth_adapter:
            # Keep the base initialization and CPU minibatch stream paired.
            with torch.random.fork_rng(devices=[]):
                self.depth_down = nn.Linear(width, 64, bias=False)
                self.depth_gate = nn.Parameter(torch.empty(depth, 64))
                nn.init.normal_(self.depth_gate, mean=1.0, std=0.05)
                self.depth_up = nn.Linear(64, width, bias=False)
                nn.init.zeros_(self.depth_up.weight)

    def block(self, hidden, anchors):
        feature_rows = hidden.unflatten(-1, (self.feature_blocks, hidden.shape[-1] // self.feature_blocks))
        hidden = F.rms_norm(feature_rows, (feature_rows.shape[-1],), eps=1e-5).flatten(1)
        shared = self.context(hidden) + self.anchor(anchors)
        shared = shared + F.silu(self.mix(shared))
        queries = shared[:, None, :] + self.depth
        if self.depth_adapter:
            gated = F.silu(self.depth_down(shared))[:, None, :] * self.depth_gate
            queries = queries + self.depth_up(gated)
        return self.output(F.silu(queries))

    def lattice(self, hidden, anchors, vocabulary, top_k=8):
        """Batched proposal tensors for a tree verifier, all on the input device."""
        scores, classes = self.block(hidden, anchors).topk(min(top_k, vocabulary.numel()), dim=-1)
        parents = self.parent(classes[:, :-1])
        children = self.child[classes[:, 1:]]
        edges = (parents @ children.transpose(-1, -2)) * self.rank_scale
        return vocabulary[classes], scores, edges

    def loss(self, hidden, anchors, labels, align_candidates=False, depth_decay=0.8):
        base = self.block(hidden, anchors)
        weights = depth_decay ** torch.arange(labels.shape[1], device=hidden.device)
        parallel = F.cross_entropy(base.transpose(1, 2), labels, reduction="none")
        valid = labels != -100
        edge = (self.parent(labels[:, :-1].clamp_min(0)) @ self.child.T) * self.rank_scale
        logits = torch.cat((base[:, :1], base[:, 1:] + edge), dim=1)
        conditional = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        loss = ((conditional + 0.3 * parallel) * weights).sum() / (valid * weights).sum()
        if align_candidates:
            scores, candidates = base.topk(min(8, base.shape[-1]), dim=-1)
            proposed = greedy_candidates(scores.detach(), candidates, self.parent.weight,
                                         self.child, self.rank_scale)
            gold = labels[:, 1:].clamp_min(0)
            parents = self.parent(proposed[:, :-1]).unsqueeze(-2)
            alternatives = candidates[:, 1:]
            negative = scores[:, 1:] + (parents * self.child[alternatives]).sum(-1) * self.rank_scale
            negative = negative.masked_fill(alternatives == gold.unsqueeze(-1), -torch.inf)
            positive = base[:, 1:].gather(-1, gold.unsqueeze(-1))
            positive = positive + (parents * self.child[gold].unsqueeze(-2)).sum(-1) * self.rank_scale
            relative = positive.squeeze(-1)
            rerank = torch.logsumexp(torch.cat((positive, negative), dim=-1), dim=-1) - relative
            # A gold continuation belongs to its gold prefix. A wrong proposal already
            # ends that prefix, so apply its supervision through the parallel loss only.
            reachable = (proposed == labels).cumprod(dim=1)[:, :-1].bool() & valid[:, 1:]
            rerank_loss = (
                rerank * reachable * weights[1:]
            ).sum() / (reachable * weights[1:]).sum().clamp_min(1)
            loss = loss + 0.1 * rerank_loss
        return loss


@torch.no_grad()
def greedy_candidates(scores, candidates, parent, child, rank_scale):
    proposed = [candidates[:, 0, 0]]
    for position in range(1, candidates.shape[1]):
        current = candidates[:, position]
        edge = (parent[proposed[-1]].unsqueeze(1) * child[current]).sum(-1) * rank_scale
        index = (scores[:, position] + edge).argmax(-1, keepdim=True)
        proposed.append(current.gather(1, index).squeeze(1))
    return torch.stack(proposed, dim=1)


def read_recording(root):
    meta = json.loads((root / "metadata.json").read_text())
    taps = meta.get("tap_layers", [])
    if (meta["version"], bool(taps)) not in {(1, False), (2, True)}:
        raise ValueError("unsupported teacher recording format")
    if (not isinstance(taps, list) or any(type(tap) is not int or tap < 0 for tap in taps)
            or taps != sorted(set(taps))
            or meta["hidden_size"] <= 0 or meta["hidden_size"] % (len(taps) + 1)):
        raise ValueError("invalid teacher feature layout")
    records = [json.loads(line) for line in (root / "sequences.jsonl").read_text().splitlines()]
    identifiers = [row["id"] for row in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("teacher recording has duplicate prompt IDs")
    shape = (meta["rows"], meta["hidden_size"])
    state_path = root / "states.f32"
    if state_path.stat().st_size != shape[0] * shape[1] * 4:
        raise ValueError("teacher recording has an incomplete hidden state file")
    offset = 0
    for row in records:
        if row["row"] != offset or any(not 0 <= t < meta["vocab_size"] for t in row["tokens"]):
            raise ValueError("teacher recording has invalid row offsets or token IDs")
        offset += len(row["tokens"])
    if offset != shape[0]:
        raise ValueError("teacher recording index does not cover all hidden states")
    return meta, records, np.memmap(state_path, dtype="<f4", mode="r", shape=shape)


def load_vocabulary(config_path, target_vocab_size):
    config = json.loads(config_path.read_text())
    if (not isinstance(config, dict) or config.get("model_type") != "ax_draft"
            or config.get("target_vocab_size") != target_vocab_size):
        raise ValueError("expected an AX Draft config for the recording's target vocabulary")
    vocabulary = config.get("vocabulary")
    if (not isinstance(vocabulary, list) or len(vocabulary) < 4
            or any(type(token) is not int or not 0 <= token < target_vocab_size for token in vocabulary)
            or len(set(vocabulary)) != len(vocabulary)):
        raise ValueError("invalid AX Draft shortlist")
    return vocabulary


def training_examples(records, states, classes, depth):
    hidden_rows, anchors, labels = [], [], []
    for record in records:
        tokens = record["tokens"]
        for index in range(len(tokens) - 1):
            following = tokens[index + 1 : index + depth + 1]
            prefix = []
            for token in following:
                if token not in classes:
                    break
                prefix.append(classes[token])
            if prefix:
                hidden_rows.append(record["row"] + index)
                anchors.append(classes.get(tokens[index], len(classes)))
                labels.append(prefix + [-100] * (depth - len(prefix)))
    return states[hidden_rows], np.asarray(anchors), np.asarray(labels)


def coverage(records, vocabulary, depths):
    """Best-case greedy decode on fixed traces, excluding the prefill token."""
    sequences = [row["tokens"][1:] for row in records]
    available = [tuple(vocabulary is None or token in vocabulary for token in seq) for seq in sequences]
    tokens = sum(map(len, sequences))
    result = {"next_token_coverage": sum(map(sum, available)) / tokens, "tokens": tokens, "depths": {}}
    for depth in depths:
        rounds = 0
        for seq in available:
            best = [0] * (len(seq) + 1)
            for index in range(len(seq) - 1, -1, -1):
                end = index
                while end < min(index + depth, len(seq)) and seq[end]:
                    end += 1
                # One target token follows the accepted draft prefix, except at the end.
                best[index] = 1 + min(best[index + 1 : min(end + 1, len(seq)) + 1])
            rounds += best[0]
        result["depths"][depth] = {"rounds": rounds, "tokens_per_round": tokens / rounds}
    return result


@torch.no_grad()
def heldout_chain(model, records, states, vocabulary, device):
    """Score free-running draft proposals against canonical recorded prefixes."""
    classes = {token: index for index, token in enumerate(vocabulary)}
    token_ids = torch.tensor(vocabulary, device=device)
    total = first_hits = top_eight = 0
    rounds = {}
    for depth in {1, min(3, model.depth.shape[0]), model.depth.shape[0]}:
        rounds[depth] = 0
    for record in records:
        tokens = record["tokens"]
        proposals = []
        for start in range(0, len(tokens) - 1, 64):
            stop = min(start + 64, len(tokens) - 1)
            row = record["row"]
            hidden = torch.as_tensor(states[row + start : row + stop].copy(), device=device)
            anchors = torch.tensor([classes.get(t, len(classes)) for t in tokens[start:stop]], device=device)
            scores, candidates = model.block(hidden, anchors).topk(min(8, len(vocabulary)), dim=-1)
            proposed = greedy_candidates(scores, candidates, model.parent.weight, model.child, model.rank_scale)
            first_top = token_ids[candidates[:, 0]]
            labels = torch.tensor(tokens[start + 1 : stop + 1], device=device).unsqueeze(1)
            first_hits += (first_top[:, :1] == labels).sum().item()
            top_eight += (first_top == labels).any(dim=1).sum().item()
            proposals.extend(token_ids[proposed].tolist())
        total += len(proposals)
        for depth in rounds:
            position = 0
            while position < len(proposals):
                accepted = 0
                for candidate, expected in zip(proposals[position][:depth], tokens[position + 1 :]):
                    if candidate != expected:
                        break
                    accepted += 1
                position += accepted + 1
                rounds[depth] += 1
    return {
        "next_token_top1": first_hits / total,
        "next_token_top8": top_eight / total,
        "tokens": total,
        "depths": {depth: {"rounds": count, "tokens_per_round": total / count}
                   for depth, count in sorted(rounds.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--holdout", nargs="+", required=True, metavar="PROMPT_ID")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    shortlist = parser.add_mutually_exclusive_group()
    shortlist.add_argument("--vocab", type=int, default=4096)
    shortlist.add_argument("--vocabulary-from", type=Path, metavar="CONFIG_JSON",
                           help="keep an AX Draft checkpoint's shortlist and ordering")
    parser.add_argument("--final-only", action="store_true",
                        help="use only the final target row in a multi-layer recording")
    parser.add_argument("--align-candidates", action="store_true",
                        help="train against the top-eight proposal and low-rank reranking rule")
    parser.add_argument("--depth-decay", type=float, default=0.8,
                        help="loss weight multiplier per successive draft position")
    parser.add_argument("--coverage-only", action="store_true",
                        help="write the held-out oracle sweep to OUTPUT as JSON instead of training")
    parser.add_argument("--depth-adapter", action="store_true",
                        help="train a rank-64 residual with one gate per draft position")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--cosine-lr", action="store_true",
                        help="decay AdamW learning rate from 1e-3 toward 1e-4 over training")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 2 <= args.depth <= 7 or min(args.width, args.rank, args.steps, args.batch_size) < 1:
        parser.error("use depth 2–7 and positive width, rank, step and batch counts")
    if args.vocab < 4:
        parser.error("the shortlist must allow at least four tokens")
    if args.coverage_only and (args.vocabulary_from or args.depth_adapter or args.cosine_lr):
        parser.error("--vocabulary-from, --depth-adapter and --cosine-lr require training")
    if not 0 < args.depth_decay <= 1:
        parser.error("--depth-decay must be in (0, 1]")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    meta, records, states = read_recording(args.recording)
    source_taps = meta.get("tap_layers", [])
    taps = source_taps
    if args.final_only and taps:
        states = states[:, -(states.shape[1] // (len(taps) + 1)):]
        taps = []
    holdout = set(args.holdout)
    if not holdout < {row["id"] for row in records}:
        parser.error("holdout IDs must exist and leave at least one training prompt")
    train = [row for row in records if row["id"] not in holdout]
    evaluation = [row for row in records if row["id"] in holdout]
    if not any(len(row["tokens"]) > 1 for row in evaluation):
        parser.error("held-out prompts must contain decode tokens")
    counts = Counter(token for row in train for token in row["tokens"][1:])
    ranked = sorted(counts, key=lambda token: (-counts[token], token))
    if args.coverage_only:
        sweep = {}
        for cap in sorted({294, 1024, 4096, args.vocab}):
            vocabulary = set(ranked[:cap])
            sweep[str(cap)] = {"actual_size": len(vocabulary), **coverage(evaluation, vocabulary, (1, 3, 7))}
        sweep["full"] = {"actual_size": meta["vocab_size"], **coverage(evaluation, None, (1, 3, 7))}
        with args.output.open("x") as output:
            json.dump(sweep, output, indent=2)
            output.write("\n")
        return
    if args.vocabulary_from:
        try:
            vocabulary = load_vocabulary(args.vocabulary_from, meta["vocab_size"])
        except (OSError, ValueError) as error:
            parser.error(str(error))
    else:
        vocabulary = ranked[: args.vocab]
    classes = {token: index for index, token in enumerate(vocabulary)}
    hidden, anchors, labels = training_examples(train, states, classes, args.depth)
    if len(vocabulary) < 4 or not len(labels):
        parser.error("the training split has too few in-vocabulary token windows")

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    hidden, anchors, labels = (
        torch.as_tensor(value, device=device) for value in (hidden, anchors, labels)
    )
    draft = AxDraft(states.shape[1], args.width, args.depth, len(vocabulary), args.rank,
                    feature_blocks=len(taps) + 1, depth_adapter=args.depth_adapter)
    draft.to(device)
    optimizer = torch.optim.AdamW(draft.parameters(), lr=1e-3)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=1e-4)
                 if args.cosine_lr else None)
    first_loss = None
    warmup_steps = args.steps // 4 if args.align_candidates else 0
    for step in range(args.steps):
        batch = torch.randint(len(labels), (args.batch_size,), device=device)
        loss = draft.loss(hidden[batch], anchors[batch], labels[batch],
                          args.align_candidates and step >= warmup_steps, args.depth_decay)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if first_loss is None:
            first_loss = float(loss.detach())
    final_loss = float(loss.detach())
    if not np.isfinite(final_loss):
        raise RuntimeError("training ended with a non-finite loss")
    holdout_chain = heldout_chain(draft.eval(), evaluation, states, vocabulary, device)

    model = {name: value.detach().cpu().contiguous() for name, value in draft.state_dict().items()}
    config = {
        "model_type": "ax_draft", "architectures": ["AxDraftBlockModel"],
        "version": 3 if args.depth_adapter else (2 if taps else 1),
        "hidden_size": states.shape[1], "target_vocab_size": meta["vocab_size"],
        "width": args.width, "depth": args.depth, "rank": args.rank, "vocabulary": vocabulary,
    }
    if taps:
        config["tap_layers"] = taps
    summary = {
        "seed": args.seed, "device": str(device), "steps": args.steps, "examples": len(labels),
        "train_prompts": [row["id"] for row in train], "holdout_prompts": sorted(holdout),
        "parameters": sum(value.numel() for value in model.values()),
        "source_tap_layers": source_taps, "draft_tap_layers": taps,
        "first_batch_loss": first_loss, "last_batch_loss": final_loss,
        "valid_labels": int((labels != -100).sum().item()),
        "align_candidates": args.align_candidates,
        "candidate_alignment_warmup_steps": warmup_steps,
        "depth_decay": args.depth_decay,
        "holdout_oracle": coverage(evaluation, set(vocabulary), (1, 3, 7)),
        "holdout_chain": holdout_chain,
    }
    if args.vocabulary_from:
        summary["fixed_vocabulary"] = True
    if scheduler is not None:
        summary["learning_rate_schedule"] = {
            "type": "cosine", "initial": scheduler.base_lrs[0],
            "after_last_step": scheduler.get_last_lr()[0],
        }
    args.output.mkdir()
    save_file(model, args.output / "model.safetensors")
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
