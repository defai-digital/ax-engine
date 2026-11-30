"""Controls for the disk-prefix overlap measurement."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import threading
import time
import unittest

if __package__:
    from . import probe_disk_prefix_overlap as probe
else:
    import probe_disk_prefix_overlap as probe


class DiskPrefixOverlapTests(unittest.TestCase):
    def test_prime_then_overlap(self):
        restore_observed = threading.Event()
        active = False

        def stream(url, payload, timeout, started):
            self.assertEqual(payload["sampling"]["top_k"], 0)
            long = len(payload["input_tokens"]) > 1
            ids = [73] * payload["max_output_tokens"]
            for index, token in enumerate(ids):
                yield "step", {"delta_tokens": [token]}, time.perf_counter() - started
                if active and not long and index == 0:
                    self.assertTrue(restore_observed.wait(2))
            yield (
                "response",
                {
                    "response": {
                        "status": "finished",
                        "prompt_tokens": payload["input_tokens"],
                        "output_tokens": ids,
                        "route": {
                            "crossover_decisions": {
                                "ax_mlx_prefix_cache_restore_source": 3 if long and active else 0,
                                "ax_mlx_prefix_cache_disk_hits": int(long and active),
                                "ax_mlx_prefix_cache_disk_admitted": int(long and not active),
                                "ax_mlx_prefix_cache_disk_store_enqueued": int(long and not active),
                                "ax_mlx_prefix_cache_reused_tokens": 16 if long and active else 0,
                            }
                        },
                    }
                },
                time.perf_counter() - started,
            )
            if long:
                restore_observed.set()

        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                prefix_tokens=16,
                decode_tokens=4,
                model_id="fixture",
                base_url="http://unused",
                prime=True,
                timeout=2,
                primed=Path(tmp) / "prime.json",
            )
            prime = probe.run(args, stream)
            args.prime = False
            args.primed.write_text(json.dumps({**prime, "schema_version": "ax.disk_prefix_overlap.v1"}))
            with self.assertRaisesRegex(ValueError, "different workload"):
                probe.run(args, stream)
            args.primed.write_text(json.dumps(prime))
            # The first short request is the solo control. Arm the rendezvous
            # only for the mixed decode request and its concurrent restore.
            calls = 0

            def mixed(*params):
                nonlocal calls, active
                calls += 1
                if calls == 2:
                    active = True
                    restore_observed.clear()
                yield from stream(*params)

            result = probe.run(args, mixed)
        self.assertEqual(result["phase"], "probe")
        self.assertTrue(result["overlapping_chunk_gaps_ms"])
        self.assertEqual(result["restore"]["output_token_ids"], [73])

    def test_queued_restore_or_fallback_cannot_report_overlap(self):
        decode = {"started_at_s": 0.0, "ttft_ms": 10.0, "stream_step_interval_ms": [20.0, 30.0]}
        route = {
            "ax_mlx_prefix_cache_restore_source": 3,
            "ax_mlx_prefix_cache_disk_hits": 1,
            "ax_mlx_prefix_cache_reused_tokens": 16,
        }
        restore = {"input_tokens": 16, "started_at_s": 0.015, "ttft_ms": 35.0, "route_decisions": route}
        self.assertEqual(
            probe.overlap_metrics(decode, restore)["overlapping_chunk_gaps_ms"], [20.0, 30.0]
        )
        clipped = probe.overlap_metrics(decode, restore)["chunk_gap_time_inside_restore_window_ms"]
        self.assertAlmostEqual(clipped[0], 15.0)
        self.assertAlmostEqual(clipped[1], 20.0)
        with self.assertRaisesRegex(ValueError, "span"):
            probe.overlap_metrics(decode, dict(restore, started_at_s=1))
        for key, value in (
            ("ax_mlx_prefix_cache_restore_source", 4),
            ("ax_mlx_prefix_cache_reused_tokens", 0),
            ("ax_mlx_prefix_cache_reused_tokens", 15),
            ("ax_mlx_prefix_cache_disk_hits", 0),
            ("ax_mlx_prefix_cache_disk_fallback_recompute", 1),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "physical"):
                probe.overlap_metrics(decode, dict(restore, route_decisions={**route, key: value}))
