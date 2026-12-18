#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""盘中工作台统一云端 LLM 离线单元测试（全 Mock，不发外网请求、不改真实配置）"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

INTRADAY_DIR = Path(__file__).resolve().parent.parent
if str(INTRADAY_DIR) not in sys.path:
    sys.path.insert(0, str(INTRADAY_DIR))

from app.analytics import intraday_t0, local_ai  # noqa: E402


class CloudAiUnifiedTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg_path = Path(self.tmp.name) / "config.json"
        self.cfg_path.write_text(
            json.dumps(
                {
                    "ai_review": {
                        "provider": "openai",
                        "openai_api_key": "sk-test-secret-key-9999",
                        "openai_base_url": "https://api.deepseek.com/v1",
                        "openai_model": "deepseek-flash",
                        "timeout_sec": 30,
                    }
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.patch = mock.patch.object(local_ai, "CONFIG_CANDIDATES", (self.cfg_path,))
        self.patch.start()
        self.engine = local_ai.LocalAIEngine()

    async def asyncTearDown(self) -> None:
        await self.engine.close()
        self.patch.stop()
        self.tmp.cleanup()

    def test_status_and_no_key_leak(self) -> None:
        self.assertTrue(self.engine.has_cloud_llm())
        st = self.engine.get_status()
        self.assertTrue(st["cloud_configured"])
        self.assertEqual(st["cloud_provider"], "openai")
        self.assertEqual(st["cloud_model"], "deepseek-flash")
        self.assertEqual(st["active_engine"], "云端LLM (deepseek-flash)")
        self.assertNotIn("sk-test-secret-key-9999", json.dumps(st))

    async def test_direction_advice_cloud_and_fallback(self) -> None:
        snap = {
            "timestamp": "10:15:00",
            "session": {"label": "盘中交易"},
            "analysis": {"score": 68.5, "regime": "偏多", "style": {"label": "成长"}},
            "breadth": {"up": 3200, "down": 1800},
            "turnover_forecast": {"label": "放量 +12%", "vs_yesterday_pct": 12.0},
            "flow": {"summary": {"main": 4.2e8, "recent_15m_delta": 1.1e8}},
            "top_etfs": [],
            "sectors": {"industry": {"inflow": [{"name": "半导体"}], "outflow": [{"name": "煤炭"}]}},
        }
        news = [{"time": "10:12", "title": "测试利好", "ai": {"important": True, "label": "偏利多", "sentiment": "bull"}}]

        mock_resp = json.dumps(
            {
                "stance": "温和偏多",
                "stance_type": "bull",
                "confidence": 78,
                "summary": "量能温和放大，主力净流入半导体主线。",
                "focus": "半导体、算力芯片",
                "risk": "防冲高回落",
            },
            ensure_ascii=False,
        )
        with mock.patch.object(self.engine, "_call_openai_compat", new=mock.AsyncMock(return_value=(mock_resp, "云端LLM (deepseek-flash)"))):
            adv = await self.engine.generate_direction_advice(snap, news, force_record=True)
        self.assertEqual(adv["engine"], "云端LLM (deepseek-flash)")
        self.assertEqual(adv["stance"], "温和偏多")
        self.assertEqual(adv["confidence"], 78)

        # 云端异常时降级到内置规则引擎
        with mock.patch.object(self.engine, "_call_openai_compat", new=mock.AsyncMock(side_effect=RuntimeError("network err"))):
            adv_fb = await self.engine.generate_direction_advice(snap, news, force_record=False)
        self.assertEqual(adv_fb["engine"], "内置极速金融研判引擎")

    async def test_enrich_news_with_cloud_and_cache(self) -> None:
        items = [
            {
                "id": "n1",
                "raw_text": "工信部加快AI算力部署",
                "ai": {"important": True, "sentiment": "bull", "label": "偏利多"},
            }
        ]
        mock_news_resp = json.dumps(
            {
                "items": [
                    {
                        "id": "n1",
                        "sentiment": "bull_strong",
                        "label": "重大利多",
                        "sectors": ["AI/算力"],
                        "reason": "政策直接催化算力建设",
                    }
                ]
            },
            ensure_ascii=False,
        )
        call_mock = mock.AsyncMock(return_value=(mock_news_resp, "云端LLM (deepseek-flash)"))
        with mock.patch.object(self.engine, "_call_openai_compat", new=call_mock):
            out1 = await self.engine.enrich_news_with_llm(items)
            out2 = await self.engine.enrich_news_with_llm(items)
        self.assertEqual(call_mock.await_count, 1)
        self.assertEqual(out1[0]["ai"]["engine"], "云端LLM (deepseek-flash)")
        self.assertEqual(out2[0]["ai"]["label"], "重大利多")

    async def test_decide_t0_signal_cache_and_integration(self) -> None:
        mock_t0 = json.dumps({"choice": "利多", "confidence": 82}, ensure_ascii=False)
        call_mock = mock.AsyncMock(return_value=(mock_t0, "云端LLM (deepseek-flash)"))
        with mock.patch.object(self.engine, "_call_openai_compat", new=call_mock):
            r1 = await self.engine.decide_t0_signal("IM0", "中证1000期指主力(IM)", "5m放量突破", "2026-12-17 10:30")
            r2 = await self.engine.decide_t0_signal("IM0", "中证1000期指主力(IM)", "5m放量突破", "2026-12-17 10:30")
        self.assertEqual(call_mock.await_count, 1)
        self.assertIsNotNone(r1)
        self.assertEqual(r1["engine"], "云端LLM (deepseek-flash)")
        self.assertEqual(r2["confidence"], 82)

        # 验证 intraday_t0 保持原 Laya 文案（前横盘后急跌至下轨触发 buy_pts >= 40）
        bars = [
            {
                "time": f"10:{i:02d}",
                "open": 11.0 + (0.02 if i % 2 == 0 else -0.02),
                "high": 11.05,
                "low": 10.95,
                "close": 11.0 + (0.01 if i % 2 == 0 else -0.01),
                "volume": 1000,
            }
            for i in range(1, 31)
        ]
        bars.append({"time": "10:31", "open": 10.95, "high": 10.96, "low": 10.60, "close": 10.62, "volume": 2000})
        bars.append({"time": "10:32", "open": 10.62, "high": 10.65, "low": 10.20, "close": 10.25, "volume": 3000})
        bars.append({"time": "10:33", "open": 10.25, "high": 10.35, "low": 10.10, "close": 10.28, "volume": 4000})
        laya_mock = {"sentiment": "bull", "label": "偏利多", "confidence": 82, "engine": "Laya (laya-t0)"}
        sig = intraday_t0.analyze_5m_t0_signal("300840", "酷特智能", bars, laya_result=laya_mock)
        self.assertEqual(sig["engine"], "5m共振 + Laya (laya-t0)")
        self.assertEqual(sig["action_type"], "buy")

    async def test_gemini_uses_header_instead_of_query(self) -> None:
        captured: dict = {}

        class _DummyResp:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"candidates": [{"content": {"parts": [{"text": '{"stance":"震荡"}'}]}}]}

        async def _fake_post(url, **kwargs):
            captured["url"] = url
            captured["kwargs"] = kwargs
            return _DummyResp()

        with mock.patch.object(self.engine._client, "post", side_effect=_fake_post):
            txt, _ = await self.engine._call_gemini(
                {"gemini_api_key": "gem-local-key", "gemini_model": "gemini-2.5-flash", "timeout_sec": 20},
                "sys",
                "usr",
            )
        self.assertIn("震荡", txt)
        self.assertNotIn("params", captured["kwargs"])
        self.assertEqual(captured["kwargs"]["headers"]["x-goog-api-key"], "gem-local-key")

    async def test_cloud_call_keeps_intraday_timeout_cap(self) -> None:
        """盘中调用不继承复盘用的全局 timeout_sec：配置 180 秒时仍最长等待 25 秒"""
        captured: dict = {}

        class _DummyResp:
            def __init__(self, body: dict) -> None:
                self._body = body
                self.status_code = 200
                self.text = ""

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return self._body

        async def _fake_post(url, **kwargs):
            captured["timeout"] = kwargs.get("timeout")
            if "generateContent" in url:
                return _DummyResp({"candidates": [{"content": {"parts": [{"text": '{"stance":"震荡"}'}]}}]})
            return _DummyResp({"choices": [{"message": {"content": '{"stance":"震荡"}'}}]})

        with mock.patch.object(self.engine._client, "post", side_effect=_fake_post):
            await self.engine._call_gemini({"gemini_api_key": "k", "timeout_sec": 180}, "sys", "usr")
            self.assertEqual(captured["timeout"], 25.0)
            await self.engine._call_openai_compat({"openai_api_key": "k", "timeout_sec": 180}, "sys", "usr")
            self.assertEqual(captured["timeout"], 25.0)

    async def test_missing_llm_client_degrades_gracefully(self) -> None:
        """盘中目录单独部署、缺少根目录 llm_client.py 时：服务可启动，云端 LLM 不可用并回退本地/规则"""
        with mock.patch.object(local_ai, "llm_client", None):
            cfg = self.engine._load_workbench_ai_config()
            self.assertEqual(cfg["provider"], "ollama")
            self.assertFalse(self.engine.has_cloud_llm())
            self.assertEqual(local_ai._extract_json_block('前置说明 {"a": 1} 后缀'), {"a": 1})
            self.assertEqual(local_ai._extract_json_block('```json\n{"a": 2}\n```\n[注：仅作参考]'), {"a": 2})
            with self.assertRaises(ValueError):
                local_ai._extract_json_block("没有 JSON 的输出")
            # 显式配置 provider=rule 时应保留 rule，而不是强制改为 ollama
            self.engine._cfg_cache = {"provider": "rule", "timeout_sec": 15}
            self.engine._cfg_mtime = 1e18
            with mock.patch.object(local_ai, "CONFIG_CANDIDATES", (Path(__file__),)):
                cfg_rule = self.engine._load_workbench_ai_config()
            self.assertEqual(cfg_rule["provider"], "rule")
            self.assertEqual(cfg_rule["timeout_sec"], 15)
        self.assertTrue(self.engine.has_cloud_llm())


if __name__ == "__main__":
    unittest.main()
