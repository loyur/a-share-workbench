#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tushare 令牌桶限流、指数退避与报告归档兼容性离线测试"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import common  # noqa: E402
import fetch_data  # noqa: E402
import render_report  # noqa: E402


class FetchRateLimitAndReportTests(unittest.TestCase):
    def test_tushare_api_uses_https(self) -> None:
        self.assertTrue(fetch_data.API_URL.startswith("https://"))

    def test_token_bucket_rate_limits_concurrent_threads(self) -> None:
        limiter = fetch_data._TokenBucketRateLimiter(rate=10.0, capacity=2.0)
        timestamps: list[float] = []
        lock = threading.Lock()

        def worker() -> None:
            limiter.acquire()
            with lock:
                timestamps.append(time.monotonic())

        threads = [threading.Thread(target=worker) for _ in range(5)]
        t0 = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed = time.monotonic() - t0
        # 5 calls with burst=2 and rate=10/s require at least ~0.25s for 3 extra tokens
        self.assertEqual(len(timestamps), 5)
        self.assertGreaterEqual(elapsed, 0.20)

    def test_ts_call_rate_limit_backoff_and_non_retryable(self) -> None:
        class _DummyResp:
            def __init__(self, payload: dict):
                self._payload = payload

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return self._payload

        class _DummyClient:
            def __init__(self, payloads: list[dict]):
                self.payloads = list(payloads)
                self.calls = 0

            def post(self, *_args, **_kwargs):
                self.calls += 1
                return _DummyResp(self.payloads.pop(0))

        # 1. Rate-limit error retries with penalize and succeeds on 2nd attempt
        client_ok = _DummyClient(
            [
                {"code": 40203, "msg": "抱歉，您每分钟最多访问该接口200次"},
                {"code": 0, "data": {"fields": ["cal_date"], "items": [["20261217"]]}},
            ]
        )
        with mock.patch("fetch_data._get_http_client", return_value=client_ok), \
             mock.patch("fetch_data._TS_RATE_LIMITER.acquire"), \
             mock.patch("fetch_data._TS_RATE_LIMITER.penalize") as mock_pen, \
             mock.patch("fetch_data.time.sleep") as mock_sleep:
            rows = fetch_data.ts_call("tok", "trade_cal", retries=3)
            self.assertEqual(rows, [{"cal_date": "20261217"}])
            self.assertEqual(client_ok.calls, 2)
            mock_pen.assert_called_once()
            mock_sleep.assert_called_once()

        # 2. Non-retryable auth error fails immediately without sleep
        client_auth = _DummyClient([{"code": -2001, "msg": "抱歉，您没有接口访问权限"}])
        with mock.patch("fetch_data._get_http_client", return_value=client_auth), \
             mock.patch("fetch_data._TS_RATE_LIMITER.acquire"), \
             mock.patch("fetch_data.time.sleep") as mock_sleep2:
            with self.assertRaises(RuntimeError):
                fetch_data.ts_call("tok", "trade_cal", retries=3)
            self.assertEqual(client_auth.calls, 1)
            mock_sleep2.assert_not_called()

    def test_build_archive_html_pure_data_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            reports_dir = tmp_dir / "reports"
            data_dir = tmp_dir / "data"
            archive_path = tmp_dir / "archive.html"
            reports_dir.mkdir()
            data_dir.mkdir()
            (reports_dir / "2026-12-17.html").write_text("<html></html>", encoding="utf-8")

            with mock.patch.object(render_report, "REPORTS_DIR", reports_dir), \
                 mock.patch.object(render_report, "DATA_DIR", data_dir), \
                 mock.patch.object(render_report, "ARCHIVE_HTML_PATH", archive_path):
                render_report.rebuild_archive_index()
                html = archive_path.read_text(encoding="utf-8")
                self.assertIn('<span class="tag-pure">纯数据</span>', html)
                self.assertIn("2026-12-17", html)


if __name__ == "__main__":
    unittest.main()
