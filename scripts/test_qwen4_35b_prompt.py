"""Offline controls for the bounded Qwen4 prompt and image protocol."""

import os
from pathlib import Path

import pytest

from qwen4_35b_prompt import Qwen4Tokenizer, image_input, request


def test_documented_native_chat_ids():
    source = os.environ.get("AX_QWEN4_35B_SOURCE")
    if not source:
        pytest.skip("set AX_QWEN4_35B_SOURCE to the pinned tokenizer directory")
    tokenizer = Qwen4Tokenizer(Path(source))
    payload = request(
        tokenizer, "Write a Python function to merge two sorted linked lists. <think>", None, 8
    )
    assert payload["token_ids"] == [
        248045,
        8678,
        198,
        24342,
        286,
        4879,
        369,
        716,
        310,
        1496,
        13,
        248046,
        198,
        248045,
        846,
        198,
        7734,
        264,
        12654,
        709,
        310,
        10562,
        1330,
        10300,
        10278,
        11140,
        13,
        361,
        26003,
        29,
        248046,
        198,
        248045,
        74455,
        198,
        248068,
    ]
    for text in ["a\n\n  b", "naïve 🐈", "<|im_end|>", "<think>"]:
        assert tokenizer.decode(tokenizer.ordinary(text)) == text
        assert max(tokenizer.ordinary(text)) < 248044


def test_tokenizer_identity(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected Qwen4 tokenizer artifact"):
        Qwen4Tokenizer(tmp_path)


def test_image_merge_group_and_temporal_order(tmp_path):
    import numpy as np
    from PIL import Image

    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    rgb[:16, 16:32, 0] = 255
    rgb[16:32, :16, 1] = 255
    rgb[16:32, 16:32, 2] = 255
    path = tmp_path / "image.png"
    Image.fromarray(rgb).save(path)
    media = image_input(path, 17)
    assert (media["placeholder_index"], media["num_patches"], media["soft_token_count"]) == (
        17,
        256,
        64,
    )
    patches = np.array(media["patches"]).reshape(256, 3, 2, 16, 16)
    np.testing.assert_array_equal(patches[:, :, 0], patches[:, :, 1])
    np.testing.assert_array_equal(
        patches[:5, :, 0, 0, 0], [[-1, -1, -1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]]
    )
    Image.new("RGB", (257, 256)).save(path)
    with pytest.raises(ValueError, match="divisible by 32"):
        image_input(path, 0)
