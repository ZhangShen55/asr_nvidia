from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.api.routes import asr
from app.main import app


class PlatformQwenRouteTests(TestCase):
    def setUp(self):
        self.client = TestClient(app)
        enabled = patch.object(asr, "qwen_settings", SimpleNamespace(qwen_asr_enabled=True))
        enabled.start()
        self.addCleanup(enabled.stop)

    def post(self, data):
        return self.client.post(
            "/v1.1.8/seacraft_asr",
            data=data,
            files={"audioFile": ("test.wav", b"example", "audio/wav")},
        ).json()

    def test_qwen_response_preserves_platform_fields(self):
        backend_response = {
            "language": "English", "language_ratio": {"en": 100.0},
            "segments": [{"segment_text": "Example.", "bg": "0.00", "ed": "1.00",
                          "speed": 1, "segment_words": [], "role": None, "emotion": None}],
            "text": "Example.", "speed_info": [], "load_audio_time_ms": "1.00",
            "gpu_time_ms": "2.00",
        }
        with patch.object(asr, "api_asr_v3", AsyncMock(return_value=backend_response)) as qwen:
            result = self.post({"language": "EN", "showSpk": "false", "showEmotion": "false"})
        request = qwen.await_args.args[0]
        self.assertEqual(request.language, "en")
        self.assertEqual(set(result), {
            "language", "segments", "text", "speed_info", "load_audio_time_ms", "gpu_time_ms",
        })
        self.assertEqual(result["language"], "en")
        self.assertNotIn("role", result["segments"][0])
        self.assertNotIn("emotion", result["segments"][0])

    def test_timestamps_and_enabled_hotwords_never_use_qwen(self):
        for data in ({"wordTimestamps": "true"}, {"hotWords": "term"}):
            with (
                self.subTest(data=data),
                patch.object(asr, "settings", SimpleNamespace(ban_hotword=False)),
                patch.object(asr, "load_models_if_needed", AsyncMock()) as load,
                patch.object(asr, "prepare_asr_context", AsyncMock(return_value=({"code": 4008}, None))),
                patch.object(asr, "api_asr_v3", AsyncMock()) as qwen,
            ):
                self.assertEqual(self.post(data), {"code": 4008})
                load.assert_awaited_once()
                qwen.assert_not_awaited()
