import io
import unittest
import zipfile
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from metrics import errors, latency, report
from providers import sarvam
from study import CFG, ece, finish, gate, refit, route, state, summary


class Tests(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(errors("भारत దేశం!", "भारत దేశం")["we"], 0)
        self.assertEqual(errors("ONE two", "one three four")["we"], 2)
        self.assertEqual(latency(list(range(1, 51))), dict(median_ms=25.5, p95_ms=48))
        rows = [
            dict(
                path="vita",
                kind="speech",
                lang="en",
                source="test",
                ms=1,
                **errors(r, h),
            )
            for r, h in [("a", "b"), ("a b c", "a b c")]
        ]
        rows.append(dict(rows[0], error="failed"))
        stats = next(iter(report(rows).values()))
        self.assertEqual((stats["failed"], stats["wer_pct"]), (1, 25))

    def test_privacy(self):
        for private, online in [(True, True), (False, False)]:
            r = route([], "adaptive", "hi", "speech", private, online, 0.1)
            self.assertFalse(r["shadow"])
            self.assertEqual(list(r["scores"]), ["vita"])
            with self.assertRaises(ValueError):
                route([], "api-only", "hi", "speech", private, online, 1)

    def test_shadow(self):
        rng = Mock()
        rng.random.return_value = 0
        rng.choice.return_value = "vita"
        r = route([], "fixed", "te", "speech", False, True, 0.5, rng)
        r.update(times={"vita": 100, "sarvam": 20}, participant="p", elapsed_ms=120)
        gate(r, 0.8)
        self.assertTrue(r["auto"])
        finish(r, "keep", 11, {"vita": "yes", "sarvam": "no"}, "yes")
        self.assertEqual(r["winner"], "vita")
        self.assertEqual(summary([r])["fixed"]["regret_pct"], 100)
        w = refit([r], CFG["weights"])
        self.assertAlmostEqual(sum(w), 1)
        self.assertGreaterEqual(min(w), 0)

    def test_labels(self):
        r = {}
        r.update(path="vita", temps={"vita": 1}, threshold=0.8, shadow=False)
        gate(r, None)
        self.assertFalse(r["auto"])
        gate(r, 0.9)
        self.assertEqual(finish(r, "undo", 10, {}, "")["label"], 0)
        self.assertEqual(finish(r, "undo", 11, {}, "")["label"], 1)
        with self.assertRaises(ValueError):
            finish(r, "keep", 3, {}, "")

    def test_adaptation(self):
        rows = [
            dict(raw=0.9, label=0, path=p, auto=True) for p in ["vita", "sarvam"] * 10
        ]
        self.assertEqual(state(rows[:-1], "adaptive")["threshold"], 0.8)
        self.assertAlmostEqual(state(rows, "adaptive")["threshold"], 0.8475)
        self.assertGreater(state(rows, "adaptive")["temps"]["vita"], 1)
        self.assertEqual(state(rows, "fixed")["threshold"], 0.8)
        self.assertAlmostEqual(ece(rows, "raw"), 0.9)

    @patch.dict("os.environ", SARVAM_API_KEY="test")
    @patch("providers.requests.request")
    def test_sarvam(self, call):
        with patch("providers.speech_client") as client:
            transcribe = client.return_value.speech_to_text.transcribe
            transcribe.return_value.transcript = "hello"
            self.assertEqual(sarvam("speech", "en", b"wav"), ("hello", None))
            transcribe.assert_called_once_with(
                file=("clip.wav", b"wav", "audio/wav"),
                model="saaras:v3",
                language_code="en-IN",
                mode="transcribe",
            )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("output.md", "abc")
        start, status, end = Mock(), Mock(), Mock()
        start.json.return_value = {"job_id": "job"}
        status.json.return_value = {"status": "completed"}
        end.content = buf.getvalue()
        call.side_effect = [start, status, end]
        self.assertEqual(sarvam("image", "en", b"png"), ("abc", None))

    def test_ui(self):
        ui = AppTest.from_file("app.py").run(timeout=20)
        self.assertFalse(ui.exception)
        ui.button[1].click().run()
        self.assertEqual(ui.button[0].label, "Undo")
        self.assertEqual(ui.session_state["note"], "Order 42")
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            before = os.getcwd()
            try:
                os.chdir(d)
                ui.button[0].click().run()
                self.assertFalse(ui.exception)
                self.assertEqual(ui.session_state["note"], "")
            finally:
                os.chdir(before)


class ReplayTests(unittest.TestCase):
    def test_offline_replay(self):
        from compare import load
        from replay import replay

        a = load("vita-t4.jsonl")
        b = load("sarvam-speech.jsonl", "sarvam-vision.jsonl")
        result = replay(a, b, "adaptive")
        self.assertEqual(result["participants"], 0)
        self.assertEqual(result["automatic_by_kind"], {"speech": 2, "image": 40})
        self.assertEqual(result["shadow_pairs"], 20)
        self.assertEqual(result["shadow_misses"], 3)
        self.assertEqual(result["all_pairs_regret_pct"], 3)
        self.assertAlmostEqual(result["final"]["threshold"], 0.79088637)
