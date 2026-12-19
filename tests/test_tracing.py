"""Assert the trace the Sentry SDK would send, without a Sentry account.

A fake model replays two tool calls (one good, one broken) and an answer.
The SDK gets a local capture transport, so the test inspects the real
envelope rather than our own bookkeeping.
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sentry_sdk
from sentry_sdk.transport import Transport

from gempawatch import tracing, verifier
from gempawatch.agent import GempaWatch, parse_action
from gempawatch.tools import Feeds, Toolbox, haversine_km, snapshot_dir


class Capture(Transport):
    def __init__(self):
        self.envelopes = []

    def capture_envelope(self, envelope):
        self.envelopes.append(envelope)

    def spans(self):
        out = []
        for env in self.envelopes:
            for item in env.items:
                payload = item.payload.json if item.payload else None
                if not payload:
                    continue
                if item.type == "span":
                    out.extend(payload.get("items", [payload]))
                elif item.type in ("transaction", "event"):
                    if payload.get("spans") is not None or payload.get("contexts"):
                        out.append(payload)
                        out.extend(payload.get("spans") or [])
        return out


class FakeModel:
    def __init__(self, replies):
        self.replies = list(replies)

    def create_chat_completion(self, messages, **kw):
        text = self.replies.pop(0)
        return {
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self.box = Toolbox(Feeds(snapshot_dir()), version="v2")

    def test_latest_is_normalised_to_wib(self):
        q = self.box.latest_quake()
        self.assertEqual(q["magnitude"], 5.9)
        self.assertEqual(q["time_wib"], "2026-12-19 13:03:03 WIB")
        self.assertEqual(q["depth_km"], 15.0)

    def test_tsunami_statement_comes_from_the_feed_that_makes_one(self):
        self.assertEqual(self.box.latest_quake()["tsunami_statement_bmkg"],
                         "Tidak berpotensi tsunami")

    def test_small_felt_quake_has_no_tsunami_statement(self):
        bantul = [q for q in self.box.felt_quakes(5) if "Bantul" in q["region"]][0]
        self.assertIn("no tsunami statement", bantul["tsunami_statement_bmkg"])

    def test_distance(self):
        self.box.latest_quake()
        d = self.box.distance_from_city("Cilegon", -4.92, 130.44)
        self.assertAlmostEqual(d["distance_km"], 2706.1, delta=1)

    def test_unknown_city_raises(self):
        with self.assertRaises(ValueError):
            self.box.distance_from_city("Atlantis", 0, 0)


class VerifierTest(unittest.TestCase):
    def setUp(self):
        box = Toolbox(Feeds(snapshot_dir()), version="v2")
        box.latest_quake()
        self.evidence = box.evidence

    def test_correct_answer_passes(self):
        self.assertEqual(verifier.check(
            "Magnitude 5.9 at 13:03 WIB, 15 km deep near Seram. "
            "BMKG says tidak berpotensi tsunami.", self.evidence), [])

    def test_invented_magnitude_fails(self):
        self.assertTrue(verifier.check("Magnitude 6.4 at 13:03 WIB.", self.evidence))

    def test_utc_clock_labelled_wib_fails(self):
        self.assertTrue(verifier.check("Magnitude 5.9 at 06:03 WIB.", self.evidence))

    def test_invented_tsunami_warning_fails(self):
        self.assertTrue(verifier.check(
            "Magnitude 5.9. A tsunami warning is in effect.", self.evidence))


class ParseTest(unittest.TestCase):
    def test_json_in_fence_and_prose(self):
        self.assertEqual(parse_action('Sure!\n```json\n{"tool":"latest_quake","args":{}}\n```')["tool"],
                         "latest_quake")

    def test_no_json(self):
        self.assertIsNone(parse_action("The earthquake was big."))


class TraceShapeTest(unittest.TestCase):
    def test_sdk_emits_agent_chat_and_tool_spans(self):
        capture = Capture()
        sentry_sdk.init(
            dsn="https://public@example.com/1",
            transport=capture,
            traces_sample_rate=1.0,
            data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        )
        model = FakeModel([
            '{"tool":"latest_quake","args":{}}',
            '{"tool":"distance_from_city","args":{"city":"Atlantis","latitude":0,"longitude":0}}',
            '{"final":"Magnitude 5.9 at 13:03 WIB, 15 km deep near Seram."}',
        ])
        run = GempaWatch(model, Feeds(snapshot_dir()), version="v2").ask("t1", "Latest quake?")
        sentry_sdk.flush(timeout=5)

        self.assertEqual(run.tool_errors, 1)
        spans = capture.spans()
        blob = json.dumps(spans, default=str)
        self.assertIn("gen_ai.invoke_agent", blob)
        self.assertIn("gen_ai.chat", blob)
        self.assertIn("gen_ai.execute_tool", blob)
        self.assertIn("gen_ai.usage.input_tokens", blob)
        self.assertIn("gempawatch-v2-t1", blob)
        print(f"\ncaptured {len(spans)} span records")


if __name__ == "__main__":
    unittest.main(verbosity=2)
