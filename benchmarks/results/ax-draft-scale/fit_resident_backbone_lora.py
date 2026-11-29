"""Fit and requantize two 0.8B transformer blocks against a frozen target."""

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from materialize_resident_lora import apply_fitted_tensors, digest
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.lora import LoRALinear
from probe_resident_mtp_tail import MtpTail
from resident_rounds import expected_rounds, greedy_hit_probability, greedy_rounds
from resident_trajectory import replay
from train_block_continuation import first_eos_end
from train_resident_adapter import normalized, quantized_head, readout

parser = argparse.ArgumentParser(description=__doc__)
for name in ("resident", "adapter", "readout", "rollouts", "output"):
    parser.add_argument("--" + name, type=Path, required=True)
parser.add_argument(
    "--mixed-code",
    action="store_true",
    help="stratify MBPP and long-code trajectories and reward consecutive correct proposals",
)
parser.add_argument(
    "--round-objective",
    action="store_true",
    help="train for fewer two-proposal verification rounds on mixed coding rollouts",
)
parser.add_argument(
    "--round-margin-temperature",
    type=float,
    help="use a smoothed target-versus-runner-up margin for the round loss",
)
parser.add_argument(
    "--depth-fold",
    type=Path,
    help="start from a distilled four-block removal and fit the retained late attention layers",
)
parser.add_argument(
    "--trajectory-objective",
    action="store_true",
    help="train on width-three round starts with MTP and committed-history copies",
)
args = parser.parse_args()
if args.trajectory_objective and not args.round_objective:
    parser.error("--trajectory-objective requires --round-objective")
if args.round_margin_temperature is not None and (
    not args.round_objective
    or not np.isfinite(args.round_margin_temperature)
    or args.round_margin_temperature <= 0
):
    parser.error(
        "--round-margin-temperature needs --round-objective and a finite positive temperature"
    )
if args.round_objective and not args.mixed_code:
    parser.error("--round-objective requires --mixed-code")
small = args.resident.resolve()
out = args.output
out.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(1210)
mx.random.seed(1210)
lm = load(str(small))[0].language_model
net = lm.model
mtp = MtpTail(lm, small / "mtp.safetensors") if args.trajectory_objective else None


def load_depth_fold(net, pack, directory):
    binding = json.loads((directory / "folded-depth.json").read_text())
    checkpoint = directory / "folded-down.safetensors"
    if (
        digest(pack / "model.safetensors") != binding["teacher_sha256"]
        or digest(checkpoint) != binding["weights_sha256"]
    ):
        raise ValueError("Depth fold does not match this model or checkpoint")
    start = binding["start"]
    if (
        len(net.layers) != 24
        or binding["count"] != 4
        or start not in (4, 8, 12)
        or any(layer.is_linear != ((i + 1) % 4 != 0) for i, layer in enumerate(net.layers))
    ):
        raise ValueError("Need a four-block fold that retains both late attention layers")
    down = net.layers[start - 1].mlp.down_proj
    tensors = mx.load(str(checkpoint))
    for key in ("weight", "scales"):
        value = tensors["down." + key]
        original = getattr(down, key)
        if value.shape != original.shape or value.dtype != original.dtype:
            raise ValueError("Incompatible distilled down projection")
        setattr(down, key, value)
    retained = [i for i in range(24) if i not in range(start, start + 4)]
    net.layers = [net.layers[i] for i in retained]
    return retained, binding


source_layers = list(range(len(net.layers)))
if args.depth_fold:
    source_layers, fold_binding = load_depth_fold(net, small, args.depth_fold)
net.freeze()
base = mx.load(str(args.adapter))
pack = quantized_head(small)
vocab = json.loads(args.readout.read_text())["tokens"]
bank = {}
continuations = {}
sources = set()
prompts = set()
for split in ("fit", "cal"):
    root = args.rollouts / split
    for row in json.loads((root / "manifest.json").read_text()):
        with np.load(root / row["file"]) as f:
            tokens = f["tokens"].tolist()
            start = row["anchor_start"]
            n = min(112, len(tokens) - start - 1, len(f["h"]))
            if args.trajectory_objective:
                n = first_eos_end(tokens[start + 1 : start + n + 1])
            if start < 1 or n < 5:
                continue
            key = row["symbol"]
            source = row["source_sha256"]
            prompt = tuple(tokens[:start])
            if key in bank or source in sources or prompt in prompts:
                raise ValueError(f"duplicate task, source or prompt in rollouts: {key}")
            sources.add(source)
            prompts.add(prompt)
            v = np.array(sorted(set(vocab + tokens[:start])), np.int32)
            mapping = {t: j for j, t in enumerate(v)}
            labels = np.array(
                [mapping.get(x, -1) for x in tokens[start + 1 : start + n + 1]], np.int32
            )
            if args.trajectory_objective:
                continuations[key] = tokens[: start + n + 1]
            bank[key] = (
                split,
                mx.array([tokens[: start + n]], mx.int32),
                mx.array(f["h"][:n]),
                mx.array(v),
                mx.array(labels),
                start,
            )
rank = 8
scale = 2.0
tuned = []
for j in (19, 23):
    layer = net.layers[source_layers.index(j)]
    for family, names in [
        ("mlp", ["gate_proj", "up_proj", "down_proj"]),
        ("self_attn", ["q_proj", "v_proj", "o_proj"]),
    ]:
        branch = getattr(layer, family)
        for name in names:
            prev = getattr(branch, name)
            new = LoRALinear.from_base(prev, r=rank, scale=scale)
            setattr(branch, name, new)
            tuned.append((f"language_model.model.layers.{j}.{family}.{name}", branch, name, new))
net.train()
# Frozen lower layers use their native prefill kernel. The differentiable GDN reference is
# required only between adapted layers.
for mod in net.layers[: source_layers.index(19)]:
    mod.eval()
names = sorted(k for k, v in bank.items() if v[0] == "fit")
if args.mixed_code:
    train, dev = [], []
    for prefix in ("mbpp-", "long-code-data-"):
        group = [name for name in names if name.startswith(prefix)]
        if len(group) <= 18:
            raise ValueError(f"Need training tasks and 18 selection tasks for {prefix}")
        rng.shuffle(group)
        dev.extend(group[:18])
        train.extend(group[18:])
    if len(train) + len(dev) != len(names):
        raise ValueError("Unrecognized task source in mixed coding rollouts")
else:
    rng.shuffle(names)
    dev = names[:18]
    train = names[18:]
held = [k for k, v in bank.items() if v[0] == "cal"]


def scores(net, key):
    _, tokens, h, ids, y, start = bank[key]
    # At rollout depth two the resident consumes its first proposal, while target conditioning
    # stays at the verified anchor.
    all_hidden = net(tokens)
    raw = all_hidden[0, start:]
    depth = []
    head = tuple(v[ids] for v in pack)
    for d in range(2):
        x = raw[d:]
        th = h[: len(raw) - d]
        corr = (
            normalized(x) @ base["hidden"] + (normalized(th) @ base["target"]) * base["depth"][d]
        ) @ base["project"]
        z = (x.astype(mx.float32) + corr).astype(mx.float16)
        logits = readout(z, head)
        depth.append(logits)
    if mtp is not None:
        # At anchor t, the tail uses backbone state t+1 and the verified second
        # candidate at t+2. Earlier prompt rows supply its causal attention cache.
        z, _, _ = mtp.teacher(all_hidden[:, :-1].astype(mx.float16), tokens[:, 1:])
        depth.append(readout(z[0, start + 1 :], head))
    return depth, y


def trajectory(key, depth):
    _, _, _, ids, _, start = bank[key]
    winners = [ids[mx.argmax(mx.stop_gradient(logits), axis=-1)] for logits in depth]
    mx.eval(winners)
    return replay(continuations[key], start, [row.tolist() for row in winners])


def loss_fn(net, key):
    depth, y = scores(net, key)
    terms, likelihoods = [], []
    for d, logits in enumerate(depth):
        labels = y[d:]
        valid = labels >= 0
        nll = nn.losses.cross_entropy(logits.astype(mx.float32), mx.maximum(labels, 0))
        terms.append((nll * valid).sum() / mx.maximum(1, valid.sum()))
        if args.mixed_code:
            if args.round_margin_temperature is None:
                likelihoods.append(mx.exp(-nll) * valid)
            else:
                likelihoods.append(
                    greedy_hit_probability(logits, labels, args.round_margin_temperature)
                )
    if args.trajectory_objective:
        starts, _ = trajectory(key, depth)
        # Minimize CE everywhere, then reward accepted prefixes at the boundaries
        # actually reached by the resident. Copy rounds have no trainable proposal.
        reward = mx.array(0.0, mx.float32)
        prefix = None
        count = len(y)
        for d, prob in enumerate(likelihoods):
            prefix = prob if prefix is None else prefix[: len(prob)] * prob
            valid_starts = [i for i in starts if i + d + 1 < count]
            if valid_starts:
                reward = reward + prefix[mx.array(valid_starts)].sum()
        return sum(terms) / (4 * len(terms)) - reward / max(1, len(starts))
    if args.mixed_code:
        first, second = likelihoods
        if args.round_objective:
            return 0.25 * (terms[0] + terms[1]) + expected_rounds(first, second) / len(first)
        # The second proposal saves a target step only if the first also matches.
        return 0.25 * (terms[0] + terms[1]) - 0.5 * (mx.mean(first) + mx.mean(first[:-1] * second))
    return (terms[0] + terms[1]) * 0.5


def eval_set(group):
    counts = [0, 0, 0, 0, 0, 0]
    rounds = 0
    trial_costs = {}
    for key in group:
        scores0, y = scores(net, key)
        a, b = [np.array(mx.argmax(s, -1)) for s in scores0[:2]]
        target = np.asarray(y)
        first = a == target
        second = b == target[1:]
        if args.trajectory_objective:
            _, outcome = trajectory(key, scores0)
            rounds += outcome["rounds"]
            trial_costs[key] = outcome
        elif args.round_objective:
            rounds += greedy_rounds(first, second)
        both = first[:-1] & second
        counts = np.add(
            counts, [len(first), sum(first), len(both), sum(both), sum(second), sum(target >= 0)]
        ).tolist()
    return dict(
        rows=counts[0],
        first=counts[1],
        pairs=counts[2],
        both=counts[3],
        second=counts[4],
        vocab_covered=counts[5],
        **({"rounds": rounds} if args.round_objective else {}),
        **({"trajectories": trial_costs} if args.trajectory_objective else {}),
    )


def fused_layers():
    return [(prefix, branch, name, mod, mod.fuse()) for prefix, branch, name, mod in tuned]


def fused_eval(keys):
    layers = fused_layers()
    for _, branch, n, _, q in layers:
        setattr(branch, n, q)
    net.eval()
    result = eval_set(keys)
    for _, branch, n, m, _ in layers:
        setattr(branch, n, m)
    net.train()
    for layer in net.layers[: source_layers.index(19)]:
        layer.eval()
    return result


if not train or not held:
    raise ValueError("need >18 fit tasks and a separate validation cohort")
net.eval()
control = eval_set(dev)
control_held = eval_set(held)
print("control", control, "held", control_held, flush=True)
net.train()
for mod in net.layers[: source_layers.index(19)]:
    mod.eval()
roundtrip = fused_eval(dev)
print("zero-update merged control", roundtrip, flush=True)
best = None
bestscore = None
best_step = None
if args.round_objective:
    # Leave the initial model eligible if every update increases validation calls.
    bestscore = (-roundtrip["rounds"], roundtrip["first"] + roundtrip["both"])
    best_step = 0
    best = {
        k: np.asarray(v.astype(mx.float32)).copy()
        for k, v in tree_flatten(net.trainable_parameters())
    }
reports = []
# Gradient only flows through LoRA A/B matrices; the resident base and target-state adapter are
# frozen.
learn = [k for k, v in tree_flatten(net.trainable_parameters())]
assert len(learn) == 2 * len(tuned) and all("lora_" in k for k in learn)
grad = nn.value_and_grad(net, loss_fn)
selections = (32, 64, 128, 192) if args.mixed_code else (24, 48, 96)
opt = optim.AdamW(learning_rate=0.00012 if args.mixed_code else 0.00025, weight_decay=0.01)
for step in range(1, selections[-1] + 1):
    key = train[int(rng.integers(len(train)))]
    loss, g = grad(net, key)
    opt.update(net, g)
    mx.eval(net.trainable_parameters(), opt.state, loss)
    if step % 8 == 0:
        print("update", step, float(loss), flush=True)
    if step in selections:
        r = fused_eval(dev)
        reports.append(dict(step=step, dev=r))
        quality = r["first"] + r["both"]
        score = (-r["rounds"], quality) if args.round_objective else quality
        print("candidate", step, r, flush=True)
        if bestscore is None or score > bestscore:
            bestscore = score
            best_step = step
            best = {
                k: np.asarray(v.astype(mx.float32)).copy()
                for k, v in tree_flatten(net.trainable_parameters())
            }
assert best
net.load_weights([(k, mx.array(v)) for k, v in best.items()], strict=False)
held_fused = fused_eval(held)
layers = fused_layers()
updates = {}
for prefix, _, _, module, fused in layers:
    if (fused.group_size, fused.bits, fused.mode) != (
        module.linear.group_size,
        module.linear.bits,
        module.linear.mode,
    ):
        raise ValueError("LoRA fusion changed base quantization")
    for suffix in ("weight", "scales", "biases"):
        val = getattr(fused, suffix, None)
        if val is not None:
            updates[f"{prefix}.{suffix}"] = val
patch = out / "fitted-layers.safetensors"
mx.save_safetensors(str(patch), updates)
dest = out / "pack"
dest.mkdir()
model = small / "model.safetensors"
result = dest / model.name
apply_fitted_tensors(model, patch, result)
for asset in small.iterdir():
    if asset.is_file() and asset.name != model.name:
        (dest / asset.name).symlink_to(asset)
binding = dict(
    base_sha256=digest(model),
    fitted_pack_sha256=digest(result),
    fitted_tensors_sha256=digest(patch),
    base_format="AXQ MXFP4",
    layers=[19, 23],
)
(out / "binding.json").write_text(json.dumps(binding, indent=2) + "\n")
# Confirm MLX reload uses exactly the quantized fused tensors for one independent task.
if args.depth_fold:
    deployment_fold = out / "depth-fold"
    deployment_fold.mkdir()
    shutil.copy2(args.depth_fold / "folded-down.safetensors", deployment_fold)
    (deployment_fold / "folded-depth.json").write_text(
        json.dumps({**fold_binding, "teacher_sha256": binding["fitted_pack_sha256"]}, indent=2)
        + "\n"
    )
ref = fused_eval(held[:1])
reloaded = load(str(dest))[0].language_model.model
if args.depth_fold:
    load_depth_fold(reloaded, dest, deployment_fold)
net = reloaded
net.eval()
assert eval_set(held[:1]) == ref
res = dict(
    control=control,
    control_holdout=control_held,
    zero_update_merge=roundtrip,
    development=reports,
    quantized_holdout=held_fused,
    selected_step=best_step,
    fit_tasks=train,
    selection_tasks=dev,
    validation_tasks=held,
    trainables=learn,
)
(out / "fit.json").write_text(json.dumps(res, indent=2) + "\n")
print("selected", bestscore, held_fused, flush=True)
