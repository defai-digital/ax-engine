"""Teacher-forced replay of the width-three resident and committed-history copy routes."""

from train_block_continuation import EOS_IDS


def copy_from_history(history, width):
    """Use the same longest-suffix, latest-occurrence tie break as SuffixHistory."""
    if width < 4:
        return ()
    history = history[-4096:]
    for length in range(min(16, len(history) - 4), 5, -1):
        suffix = history[-length:]
        for start in range(len(history) - 4 - length, -1, -1):
            if history[start : start + length] == suffix:
                next_pos = start + length
                candidate = history[next_pos : next_pos + min(7, width)]
                end = next((i for i, tok in enumerate(candidate) if tok in EOS_IDS), len(candidate))
                return candidate[:end] if end >= 4 else ()
    return ()


def replay(tokens, start, picks):
    """Return resident round starts and verification counts on a fixed greedy continuation.

    Each depth's picks are conditional on earlier proposals being correct. After the first
    rejection, all remaining proposals are discarded and the target supplies the next anchor.
    """
    count = len(tokens) - start - 1
    if (
        start < 0
        or count < 0
        or len(picks) != 3
        or any(len(row) != max(0, count - depth) for depth, row in enumerate(picks))
    ):
        raise ValueError("Unexpected number of per-boundary predictions")
    starts = []
    position = rounds = copies = pending = accepted = 0
    while position < count:
        anchor = start + position
        width = count - position - 1
        copy = copy_from_history(tokens[: anchor + 1], width) if pending < 32 else ()
        hits = 0
        if copy:
            copies += 1
            for token, target in zip(copy, tokens[anchor + 1 :], strict=False):
                if token != target:
                    break
                hits += 1
            pending += hits + 1
        else:
            if width:
                starts.append(position)
            for depth in range(min(3, width)):
                token = picks[depth][position]
                if token in EOS_IDS or token != tokens[anchor + 1 + depth]:
                    break
                hits += 1
            # The backbone can consume at most the first proposal before its MTP tail.
            pending = max(0, hits - 1)
        accepted += hits
        position += 1 + hits
        rounds += 1
        if tokens[start + position] in EOS_IDS:
            break
    return starts, dict(rounds=rounds, copies=copies, accepted=accepted)
