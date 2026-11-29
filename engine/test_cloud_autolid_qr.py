"""
Automated verification tests for:
1. Cloud API Automatic Spoken Language Detection (Soniox 60-NN hints + Google Cloud STT 4-NN auto-LID)
2. Multi-Language QR Audience Live Streaming (`partial_mt` + `final`) with 1-to-N deduplication & parallel fan-out
3. Zero-reconnect `set_lang` WebSocket switching (both LAN and isolated 4G/5G public tunnel ASGI app)
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from google_stt import GoogleCloudStreamingASR  # noqa: E402
from public_tunnel import build_isolated_public_app  # noqa: E402
from quota_tracker import CloudQuotaManager, DEFAULT_GOOGLE_AUTO_LANGS  # noqa: E402
from server import EngineRuntime  # noqa: E402
from soniox_client import SonioxRealtimeClient  # noqa: E402
from translator import TranslationResult  # noqa: E402


class _FakeAudienceWS:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_json(self, payload: dict) -> None:
        self.sent.append(payload)


class CloudAutoLidAndMultiLangQrTests(unittest.TestCase):
    def test_quota_tracker_google_auto_langs_and_audience_cloud_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "cloud_config.json"
            q_p = Path(td) / "cloud_quota.json"
            qm = CloudQuotaManager(config_path=cfg_p, quota_path=q_p)
            pub = qm.get_public_status()
            self.assertEqual(pub["google_auto_langs"], list(DEFAULT_GOOGLE_AUTO_LANGS))
            self.assertTrue(pub["audience_use_cloud"])

            updated = qm.update(
                {
                    "google_auto_langs": ["vie_Latn", "auto", "kor_Hang", "jpn_Jpan", "zho_Hans", "fra_Latn"],
                    "audience_use_cloud": False,
                }
            )
            self.assertEqual(
                updated["google_auto_langs"],
                ["vie_Latn", "kor_Hang", "jpn_Jpan", "zho_Hans"],
            )
            self.assertFalse(updated["audience_use_cloud"])

            # Verify reload persistence
            qm2 = CloudQuotaManager(config_path=cfg_p, quota_path=q_p)
            pub2 = qm2.get_public_status()
            self.assertEqual(pub2["google_auto_langs"], ["vie_Latn", "kor_Hang", "jpn_Jpan", "zho_Hans"])
            self.assertFalse(pub2["audience_use_cloud"])

    def test_soniox_auto_lid_builds_multilingual_non_strict_hints(self) -> None:
        client = SonioxRealtimeClient(
            api_key="test-key",
            source_lang="auto",
            target_lang="eng_Latn",
        )
        cfg = client._build_start_config()
        self.assertTrue(cfg["enable_language_identification"])
        self.assertNotIn("language_hints_strict", cfg)
        hints = cfg.get("language_hints") or []
        for expected in ("en", "vi", "ko", "ja", "zh"):
            self.assertIn(expected, hints)
        self.assertEqual(cfg["translation"], {"type": "one_way", "target_language": "en"})

    def test_google_stt_auto_lid_4_langs_and_script_verification(self) -> None:
        asr = GoogleCloudStreamingASR(
            api_key="AIza-test-key",
            source_lang="auto",
            target_lang="eng_Latn",
            auto_langs=["vie_Latn", "eng_Latn", "kor_Hang", "jpn_Jpan"],
        )
        captured_payload: dict = {}

        class _FakeResp:
            status_code = 200
            reason_phrase = "OK"

            def json(self) -> dict:
                # Simulate Google returning Hangul transcript even if languageCode fell back to en-US
                return {
                    "results": [
                        {
                            "languageCode": "en-US",
                            "alternatives": [{"transcript": "안녕하세요 여러분 반갑습니다."}],
                        }
                    ]
                }

        def _fake_post(url: str, headers: dict, json: dict):  # noqa: A002
            captured_payload.update(json)
            return _FakeResp()

        try:
            with patch.object(asr._client, "post", side_effect=_fake_post):
                pcm = np.ones(8000, dtype=np.int16) * 500
                text, _ms, det = asr._recognize_pcm(pcm, is_final=True)
            self.assertEqual(captured_payload["config"]["languageCode"], "vi-VN")
            self.assertEqual(
                captured_payload["config"]["alternativeLanguageCodes"],
                ["en-US", "ko-KR", "ja-JP"],
            )
            self.assertEqual(text, "안녕하세요 여러분 반갑습니다.")
            self.assertEqual(det, "kor_Hang")
        finally:
            asr.close()

    def test_asr_compatibility_allows_google_stt_auto(self) -> None:
        self.assertTrue(EngineRuntime._is_asr_compatible_with_lang("google-cloud-stt", "auto"))
        self.assertTrue(EngineRuntime._is_asr_compatible_with_lang("google-cloud-stt", "kor_Hang"))
        self.assertTrue(EngineRuntime._is_asr_compatible_with_lang("google-cloud-stt", "jpn_Jpan"))
        self.assertTrue(EngineRuntime._is_asr_compatible_with_lang("soniox-cloud", "auto"))

    def test_multilang_qr_live_partial_and_final_dedup_parallel(self) -> None:
        rt = EngineRuntime()
        try:
            rt.config.source_lang = "vie_Latn"
            rt.config.target_lang = "eng_Latn"
            rt.config.mt_mode = "cloud-api"
            rt.config.translate_partials = True

            # Force parallel Cloud fan-out path
            rt._can_parallel_audience_mt = lambda: True  # type: ignore[method-assign]

            call_counts: dict[tuple[str, bool], int] = {}
            call_lock = threading.Lock()

            def _fake_translate(
                text: str,
                source_lang: str,
                target_lang: str,
                *args,
                is_draft: bool = False,
                **kwargs,
            ) -> TranslationResult:
                with call_lock:
                    k = (target_lang, bool(is_draft))
                    call_counts[k] = call_counts.get(k, 0) + 1
                prefix = "[KO]" if target_lang == "kor_Hang" else "[JA]" if target_lang == "jpn_Jpan" else f"[{target_lang}]"
                return TranslationResult(
                    source_text=text,
                    translated_text=f"{prefix} {text}",
                    source_lang=source_lang,
                    target_lang=target_lang,
                    latency_ms=12.0,
                    engine="google-cloud",
                )

            rt.translate_text = _fake_translate  # type: ignore[method-assign]

            async def _scenario() -> None:
                rt.set_loop(asyncio.get_running_loop())
                ko_clients = [_FakeAudienceWS(), _FakeAudienceWS(), _FakeAudienceWS()]
                ja_clients = [_FakeAudienceWS(), _FakeAudienceWS()]
                follow_clients = [_FakeAudienceWS(), _FakeAudienceWS()]

                for c in ko_clients:
                    await rt.register_audience_ws(c, lang="kor_Hang")  # type: ignore[arg-type]
                for c in ja_clients:
                    await rt.register_audience_ws(c, lang="jpn_Jpan")  # type: ignore[arg-type]
                for c in follow_clients:
                    await rt.register_audience_ws(c, lang="follow")  # type: ignore[arg-type]

                summary = rt.get_audience_summary()
                self.assertEqual(summary["connected_count"], 7)
                self.assertEqual(summary["language_counts"], {"kor_Hang": 3, "jpn_Jpan": 2, "follow": 2})

                # 1) Live partial fan-out -> 3 Korean + 2 Japanese phones receive `partial_mt`, only 1 MT call per lang!
                rt._fanout_audience_partial(
                    seg_id="seg-live-1",
                    source_text="Chào mừng quý đại biểu đến hội nghị hôm nay",
                    source_lang="vie_Latn",
                    primary_target_lang="eng_Latn",
                )
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if all(any(m.get("type") == "partial_mt" for m in c.sent) for c in ko_clients + ja_clients):
                        break
                    await asyncio.sleep(0.05)

                for c in ko_clients:
                    pmts = [m for m in c.sent if m.get("type") == "partial_mt"]
                    self.assertTrue(pmts, "Korean phone should receive live partial_mt")
                    self.assertEqual(pmts[-1]["data"]["target_lang"], "kor_Hang")
                    self.assertIn("[KO]", pmts[-1]["data"]["translated_text"])
                for c in ja_clients:
                    pmts = [m for m in c.sent if m.get("type") == "partial_mt"]
                    self.assertTrue(pmts, "Japanese phone should receive live partial_mt")
                    self.assertEqual(pmts[-1]["data"]["target_lang"], "jpn_Jpan")
                    self.assertIn("[JA]", pmts[-1]["data"]["translated_text"])

                self.assertEqual(call_counts.get(("kor_Hang", True)), 1)
                self.assertEqual(call_counts.get(("jpn_Jpan", True)), 1)

                # 2) Final fan-out -> all 3 Korean + 2 Japanese phones receive `final`, still only 1 MT call per lang!
                entry = {
                    "id": "seg-live-1",
                    "paragraph_id": "p1",
                    "speaker": "",
                    "source_text": "Chào mừng quý đại biểu đến hội nghị hôm nay.",
                    "translated_text": "Welcome distinguished delegates to today's conference.",
                    "source_lang": "vie_Latn",
                    "target_lang": "eng_Latn",
                    "asr_ms": 20.0,
                    "mt_ms": 95.0,
                    "mt_engine": "google-cloud",
                    "timestamp": "09:30:00",
                }
                rt._fanout_audience_final(entry)
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if all(any(m.get("type") == "final" for m in c.sent) for c in ko_clients + ja_clients):
                        break
                    await asyncio.sleep(0.05)

                for c in ko_clients:
                    fins = [m for m in c.sent if m.get("type") == "final"]
                    self.assertTrue(fins)
                    self.assertEqual(fins[-1]["data"]["target_lang"], "kor_Hang")
                for c in ja_clients:
                    fins = [m for m in c.sent if m.get("type") == "final"]
                    self.assertTrue(fins)
                    self.assertEqual(fins[-1]["data"]["target_lang"], "jpn_Jpan")

                self.assertEqual(call_counts.get(("kor_Hang", False)), 1)
                self.assertEqual(call_counts.get(("jpn_Jpan", False)), 1)

                # 3) Zero-reconnect `set_lang` switches a Korean phone to French (`fra_Latn`) seamlessly
                with rt._history_lock:
                    rt._history.append(entry)
                sw_ws = ko_clients[0]
                sw_ws.sent.clear()
                await rt.handle_audience_ws_message(sw_ws, json.dumps({"type": "set_lang", "lang": "fra_Latn"}))  # type: ignore[arg-type]
                types_seen = [m.get("type") for m in sw_ws.sent]
                self.assertIn("lang_switching", types_seen)
                self.assertIn("history", types_seen)
                self.assertIn("lang_ready", types_seen)
                hist_msg = next(m for m in sw_ws.sent if m.get("type") == "history")
                self.assertEqual(hist_msg["data"][0]["target_lang"], "fra_Latn")
                self.assertIn("[fra_Latn]", hist_msg["data"][0]["translated_text"])
                summary_after = rt.get_audience_summary()
                self.assertEqual(summary_after["language_counts"].get("fra_Latn"), 1)
                self.assertEqual(summary_after["language_counts"].get("kor_Hang"), 2)

            asyncio.run(_scenario())
        finally:
            rt.shutdown()

    def test_soniox_mode_audience_uses_saved_google_key_for_draft_and_final(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt = EngineRuntime()
            try:
                rt.cloud_quota = CloudQuotaManager(
                    config_path=Path(td) / "cfg.json",
                    quota_path=Path(td) / "quota.json",
                )
                rt.cloud_quota.update(
                    {
                        "provider": "soniox",
                        "target_provider": "soniox",
                        "api_key": "sx-test-key",
                        "audience_use_cloud": True,
                    }
                )
                rt.cloud_quota.update(
                    {
                        "target_provider": "google",
                        "api_key": "AIza-google-key",
                    }
                )
                fake_adapter = MagicMock()
                fake_adapter.translate.return_value = TranslationResult(
                    source_text="Xin chào hội nghị",
                    translated_text="회의에 오신 것을 환영합니다",
                    source_lang="vie_Latn",
                    target_lang="kor_Hang",
                    latency_ms=85.0,
                    engine="google-cloud",
                )
                with patch.object(rt, "_get_cloud_translator", return_value=fake_adapter) as get_adapter:
                    res = rt.translate_text(
                        "Xin chào hội nghị",
                        "vie_Latn",
                        "kor_Hang",
                        mt_mode="cloud-api",
                        is_draft=True,
                        for_audience=True,
                    )
                self.assertEqual(res.engine, "google-cloud")
                self.assertEqual(res.translated_text, "회의에 오신 것을 환영합니다")
                self.assertEqual(get_adapter.call_args[0][0]["id"], "google")
            finally:
                rt.shutdown()

    def test_public_tunnel_app_supports_set_lang_ws(self) -> None:
        rt = EngineRuntime()
        try:
            rt.translate_text = lambda text, s, t, *a, **kw: TranslationResult(  # type: ignore[method-assign]
                source_text=text,
                translated_text=f"[{t}] {text}",
                source_lang=s,
                target_lang=t,
                latency_ms=5.0,
                engine="mock",
            )
            with rt._history_lock:
                rt._history.append(
                    {
                        "id": "h1",
                        "paragraph_id": "p1",
                        "speaker": "",
                        "source_text": "Xin chào",
                        "translated_text": "Hello",
                        "source_lang": "vie_Latn",
                        "target_lang": "eng_Latn",
                        "asr_ms": 10.0,
                        "mt_ms": 10.0,
                        "mt_engine": "mock",
                        "timestamp": "09:00:00",
                    }
                )
            pub_app = build_isolated_public_app(
                runtime=rt,
                pin_verifier=lambda _p: True,
                is_pin_enabled=lambda: False,
            )
            client = TestClient(pub_app)
            with client.websocket_connect("/ws/audience?lang=follow") as ws:
                _ = ws.receive_json()  # status
                hist1 = ws.receive_json()  # history (follow -> eng_Latn)
                self.assertEqual(hist1["type"], "history")
                self.assertEqual(hist1["data"][0]["target_lang"], "eng_Latn")

                ws.send_text(json.dumps({"type": "set_lang", "lang": "kor_Hang"}))
                m1 = ws.receive_json()
                m2 = ws.receive_json()
                m3 = ws.receive_json()
                self.assertEqual(m1["type"], "lang_switching")
                self.assertEqual(m2["type"], "history")
                self.assertEqual(m2["data"][0]["target_lang"], "kor_Hang")
                self.assertIn("[kor_Hang]", m2["data"][0]["translated_text"])
                self.assertEqual(m3["type"], "lang_ready")
        finally:
            rt.shutdown()

    def test_glossary_non_latin_cities_natural_while_brands_protected(self) -> None:
        from glossary import GlossaryManager

        with tempfile.TemporaryDirectory() as td:
            gm = GlossaryManager(path=Path(td) / "glossary.json")
            src = "Hội nghị FPT tại Đà Nẵng hôm nay."
            # Latin target (EN): BOTH FPT and Đà Nẵng are protected
            masked_en, pairs_en = gm.protect_terms(src, "vie_Latn", "eng_Latn")
            restored_targets_en = {t for _, t in pairs_en}
            self.assertIn("FPT", restored_targets_en)
            self.assertIn("Đà Nẵng", restored_targets_en)

            # Non-Latin targets (KO / JA): FPT stays protected, Đà Nẵng flows naturally to 다낭 / ダナン!
            for non_latin in ("kor_Hang", "jpn_Jpan", "zho_Hans"):
                masked_nl, pairs_nl = gm.protect_terms(src, "vie_Latn", non_latin)
                restored_targets_nl = {t for _, t in pairs_nl}
                self.assertIn("FPT", restored_targets_nl)
                self.assertNotIn("Đà Nẵng", restored_targets_nl)
                self.assertIn("Đà Nẵng", masked_nl)

    def test_session_logger_skips_opening_icloud_dataless_files(self) -> None:
        import stat
        from types import SimpleNamespace
        from session_logger import SessionLogger, _MACOS_SF_DATALESS

        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            f_stub = log_dir / "meeting_icloud.txt"
            f_stub.write_text("should never be opened during list_sessions", encoding="utf-8")
            sl = SessionLogger(logs_dir=log_dir)

            real_stat = Path.stat

            def _fake_stat(p: Path, *args, **kwargs):
                if p.name == "meeting_icloud.txt":
                    return SimpleNamespace(
                        st_mode=stat.S_IFREG | 0o644,
                        st_mtime=time.time(),
                        st_size=1234,
                        st_flags=_MACOS_SF_DATALESS,
                    )
                return real_stat(p, *args, **kwargs)

            with patch.object(Path, "stat", _fake_stat):
                with patch("builtins.open", side_effect=AssertionError("Must not open dataless file!")):
                    items = sl.list_sessions(limit=10)
            self.assertEqual(len(items), 1)
            self.assertIn("iCloud", items[0]["preview"])


if __name__ == "__main__":
    unittest.main()
