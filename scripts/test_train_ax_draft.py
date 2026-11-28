import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch
    from train_ax_draft import AxDraft, coverage, load_vocabulary, read_recording, training_examples
except ModuleNotFoundError as error:
    if error.name not in {"torch", "safetensors"}:
        raise
    raise unittest.SkipTest(f"missing optional training dependency: {error.name}") from error


class AxDraftTrainingTests(unittest.TestCase):
    def test_depth_adapter_is_initially_identity_and_has_trainable_residual(self):
        hidden = torch.tensor([[1., 2., -1., 3.]])
        anchors = torch.tensor([1])
        torch.manual_seed(5)
        control = AxDraft(4, 8, 3, 6, 2)
        expected_random = torch.rand(8)
        torch.manual_seed(5)
        adapted = AxDraft(4, 8, 3, 6, 2, depth_adapter=True)
        torch.testing.assert_close(torch.rand(8), expected_random, rtol=0, atol=0)
        torch.testing.assert_close(adapted.block(hidden, anchors), control.block(hidden, anchors),
                                   rtol=0, atol=0)
        adapted.block(hidden, anchors).sum().backward()
        self.assertGreater(adapted.depth_up.weight.grad.norm().item(), 0.0)

    def test_fixed_shortlist_preserves_class_order_and_checks_token_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = {"model_type": "ax_draft", "target_vocab_size": 8}
            for tokens in ([7, 0, 4, 2], [7, 0, 4, 4], [8, 0, 4, 2], [True, 0, 4, 2]):
                with self.subTest(tokens=tokens):
                    path.write_text(json.dumps(config | {"vocabulary": tokens}))
                    if tokens == [7, 0, 4, 2]:
                        self.assertEqual(load_vocabulary(path, 8), tokens)
                        with self.assertRaisesRegex(ValueError, "target vocabulary"):
                            load_vocabulary(path, 9)
                    else:
                        with self.assertRaisesRegex(ValueError, "invalid AX Draft shortlist"):
                            load_vocabulary(path, 8)

    def test_smaller_depth_decay_reduces_the_gradient_on_later_positions(self):
        torch.manual_seed(17)
        model = AxDraft(4, 8, 3, 4, 2)
        hidden = torch.ones(4, 4)
        anchors = torch.zeros(4, dtype=torch.long)
        labels = torch.tensor([[1, 2, 3]] * 4)
        relative_gradients = []
        for decay in (0.8, 0.35):
            gradient, = torch.autograd.grad(model.loss(hidden, anchors, labels, depth_decay=decay), model.depth)
            relative_gradients.append(gradient[-1].norm() / gradient[0].norm())
            masked = labels.clone()
            masked[:, -1] = -100
            masked_gradient, = torch.autograd.grad(
                model.loss(hidden, anchors, masked, depth_decay=decay), model.depth
            )
            torch.testing.assert_close(masked_gradient[-1], torch.zeros_like(masked_gradient[-1]))
        self.assertLess(relative_gradients[1], relative_gradients[0])

    def test_feature_blocks_are_normalized_independently(self):
        model = AxDraft(4, 8, 2, 4, 2, feature_blocks=2)
        features = torch.tensor([[1., -1., 10., -10.]])
        normalized = []
        hook = model.context.register_forward_pre_hook(lambda _module, args: normalized.append(args[0]))
        try:
            model.block(features, torch.tensor([0]))
        finally:
            hook.remove()
        torch.testing.assert_close(normalized[0], torch.tensor([[1., -1., 1., -1.]]),
                                   rtol=1e-5, atol=1e-5)
        self.assertEqual(model.block(torch.empty(0, 4), torch.empty(0, dtype=torch.long)).shape,
                         (0, 2, 4))

    def test_tapped_recording_requires_distinct_ordered_layer_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            meta = {"version": 2, "rows": 2, "hidden_size": 6, "vocab_size": 8}
            (root / "sequences.jsonl").write_text('{"id":"sample","row":0,"tokens":[1,2]}\n')
            np.zeros((2, 6), dtype="<f4").tofile(root / "states.f32")
            for taps in ([4, 8], [4, 4], [8, 4]):
                (root / "metadata.json").write_text(json.dumps(meta | {"tap_layers": taps}))
                if taps == [4, 8]:
                    self.assertEqual(read_recording(root)[2].shape, (2, 6))
                else:
                    with self.assertRaisesRegex(ValueError, "invalid teacher feature layout"):
                        read_recording(root)

    def test_a_missing_label_masks_its_suffix_and_keeps_other_windows(self):
        states = np.zeros((5, 2), dtype=np.float32)
        records = [{"row": 0, "tokens": [8, 1, 9, 2, 3]}]
        _hidden, anchors, labels = training_examples(records, states, {1: 0, 2: 1, 3: 2}, 3)
        np.testing.assert_array_equal(anchors, [3, 3, 1])
        np.testing.assert_array_equal(labels, [[0, -100, -100], [1, 2, -100], [2, -100, -100]])

    def test_masked_and_reachable_targets_have_finite_gradients(self):
        torch.manual_seed(0)
        model = AxDraft(2, 4, 3, 10, 2)
        hidden = torch.ones(2, 2)
        anchors = torch.tensor([10, 2])
        first = model.block(hidden, anchors).detach()[:, 0].argmax(-1)
        labels = torch.stack((first, torch.tensor([3, -100]), torch.tensor([2, -100])), dim=1)
        for aligned in (False, True):
            model.zero_grad()
            loss = model.loss(hidden, anchors, labels, aligned)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()))

    def test_oracle_excludes_prefill_and_includes_a_target_token_on_miss(self):
        records = [{"tokens": [2, 7, 8, 9, 10]}]
        shortlist = coverage(records, {7, 9}, (1, 3))
        full = coverage(records, None, (3,))
        self.assertEqual(shortlist["next_token_coverage"], 0.5)
        self.assertEqual(shortlist["depths"][1], {"rounds": 2, "tokens_per_round": 2.0})
        self.assertEqual(shortlist["depths"][3], shortlist["depths"][1])
        self.assertEqual(full["depths"][3], {"rounds": 1, "tokens_per_round": 4.0})
