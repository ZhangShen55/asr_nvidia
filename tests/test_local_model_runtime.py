"""本地模型运行时约定：进程命名、状态接口的模型显存明细与配置默认值。"""

import tempfile
import unittest
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.qwen.core.config import Settings, settings
from app.qwen.core.status import APP_VERSION, ID_ENGINE_PLACEHOLDER

class StatusContractTests(unittest.TestCase):
    def _status(self):
        from app.qwen.api.routes.status import router

        app = FastAPI()
        app.state.run_start_time = datetime.utcnow()
        app.include_router(router)
        return TestClient(app).get("/get_status").json()

    def test_status_contains_fixed_engine_id_and_version(self):
        payload = self._status()
        self.assertEqual(payload["id_engine"], ID_ENGINE_PLACEHOLDER)
        self.assertEqual(payload["appVersion"], APP_VERSION)
        self.assertEqual(payload["appVersion"], "latest")
        for key in ("onlineDone", "queuedTaskList"):
            self.assertNotIn(key, payload)
        self.assertEqual(payload["processingTaskList"], [])

    def test_status_contains_local_model_details(self):
        payload = self._status()
        models = payload["localModels"]
        self.assertEqual(set(models.keys()), {"speech_campplus", "emotion2vec"})
        for entry in models.values():
            self.assertIn("loaded", entry)
            self.assertIn("allocated_mb", entry)
            self.assertIn("instances", entry)
            self.assertIn("configured_instances", entry)
            self.assertIn("available_instances", entry)
            self.assertIn("failed_instances", entry)
            self.assertIn("busy", entry)
            self.assertIn("waiting", entry)
        self.assertEqual(models["speech_campplus"]["configured_instances"], 1)
        self.assertEqual(models["emotion2vec"]["configured_instances"], 1)
        self.assertEqual(models["speech_campplus"]["instances"], 0)
        self.assertEqual(models["emotion2vec"]["instances"], 0)

    def test_status_exposes_vad_pool_runtime(self):
        payload = self._status()
        pool = payload["vadPool"]
        self.assertEqual(pool["devices"], settings.vad_device)
        self.assertEqual(pool["configured_instances"], len(settings.vad_device))
        self.assertIn("loaded", pool)
        self.assertIn("loaded_instances", pool)
        self.assertIn("allocated_mb", pool)
        self.assertIn("busy", pool)
        self.assertIn("waiting", pool)
        self.assertNotIn("pool_max", pool)

    def test_status_exposes_resource_diagnostics_without_removing_legacy_fields(self):
        payload = self._status()
        diagnostics = payload["resourceDiagnostics"]
        self.assertIn("host", diagnostics)
        self.assertIn("vmstat", diagnostics)
        self.assertIn("gpu", diagnostics)
        self.assertIn("cache", diagnostics)
        self.assertIn("requestTelemetry", diagnostics)
        self.assertIn("processes", diagnostics)
        # 采集失败必须有明确标志，不能用 0 伪造成功采样。
        self.assertIn("available", diagnostics["host"])
        self.assertIn("available", diagnostics["gpu"])

class ConfigDefaultsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Path(directory.name) / "config.toml"
        config.write_text("", encoding="utf-8")
        self.defaults = Settings(config_path=str(config))

    def test_v2_switches_default_true(self):
        self.assertTrue(self.defaults.open_v2_role)
        self.assertTrue(self.defaults.open_v2_emotion)

    def test_instance_count_default_is_one(self):
        self.assertEqual(self.defaults.instance_count, 1)

    def test_log_limits_present(self):
        self.assertEqual(self.defaults.log_max_days, 7)
        self.assertEqual(self.defaults.log_max_size_mb, 100)
