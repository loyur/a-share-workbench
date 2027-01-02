(() => {
  const _urlParams = new URLSearchParams(window.location.search);
  const EMBEDDED = _urlParams.get("embedded") === "1";
  const REVIEW_API = (_urlParams.get("review_api") || "").replace(/\/+$/, "");
  const LOCAL_TOKEN = document.querySelector('meta[name="ashare-token"]')?.getAttribute("content") || "";
  let REVIEW_TOKEN = LOCAL_TOKEN;

  function getParentTargetOrigin() {
    try {
      if (REVIEW_API) return new URL(REVIEW_API).origin;
      if (document.referrer) return new URL(document.referrer).origin;
    } catch (_) {}
    return window.location.origin;
  }

  function _withTimeoutSignal(optsSignal, timeoutMs = 15000) {
    if (timeoutMs <= 0 || typeof AbortSignal === "undefined" || typeof AbortSignal.timeout !== "function") {
      return optsSignal;
    }
    const timeoutSig = AbortSignal.timeout(timeoutMs);
    if (optsSignal && typeof AbortSignal.any === "function") {
      return AbortSignal.any([optsSignal, timeoutSig]);
    }
    return optsSignal || timeoutSig;
  }

  function localFetch(url, opts = {}) {
    const { timeoutMs = 15000, ...rest } = opts;
    const headers = new Headers(rest.headers || {});
    if (LOCAL_TOKEN) headers.set("X-Local-Token", LOCAL_TOKEN);
    const signal = _withTimeoutSignal(rest.signal, timeoutMs);
    return fetch(url, { ...rest, headers, signal });
  }

  function reviewFetch(url, opts = {}) {
    const { timeoutMs = 15000, ...rest } = opts;
    const headers = new Headers(rest.headers || {});
    if (REVIEW_TOKEN) headers.set("X-Local-Token", REVIEW_TOKEN);
    const signal = _withTimeoutSignal(rest.signal, timeoutMs);
    return fetch(url, { ...rest, headers, signal });
  }
  const DEFAULT_WATCHLIST = ["600519", "300750", "002594", "601318", "688981"];
  const STORAGE_KEY = "a_share_workbench_watchlist_v2";

  const initialWatchlist = loadWatchlist();

  function buildFullTradingTimes() {
    const arr = [];
    for (let m = 9 * 60 + 30; m <= 11 * 60 + 30; m++) {
      const h = String(Math.floor(m / 60)).padStart(2, "0");
      const mm = String(m % 60).padStart(2, "0");
      arr.push(`${h}:${mm}`);
    }
    for (let m = 13 * 60 + 1; m <= 15 * 60; m++) {
      const h = String(Math.floor(m / 60)).padStart(2, "0");
      const mm = String(m % 60).padStart(2, "0");
      arr.push(`${h}:${mm}`);
    }
    return arr;
  }

  const FULL_TRADING_TIMES = buildFullTradingTimes();

  const CORE_INDEX_NAMES = {
    "000852": "中证1000",
    "000001": "上证指数",
    "399001": "深证成指",
    "399006": "创业板指",
    "000688": "科创50",
    "000300": "沪深300",
  };

  const state = {
    selectedIndex: "000852",
    selectedStock: initialWatchlist[0] || "600519",
    refreshMs: 20000,
    effectiveRefreshMs: 20000,
    pausedByShell: false,
    timerId: null,
    lastData: null,
    dashboardAbort: null,
    indexTrendAbort: null,
    stockTrendAbort: null,
    watchlistAbort: null,
    pulseAbort: null,
    lastT0HistorySig: "",
    watchlist: initialWatchlist,
    watchlistMap: {},
    topEtfs: [],
    alertsEnabled: false,
    showMicroOverlay: true,
    alertCooldown: {},
    searchTimer: null,
    newsImportantOnly: true,
    seenNewsIds: new Set(),
    newsMap: {},
    lastNewsSignature: "",
    todaySignals: [],
    inFlight: {
      news: false,
      t0: false,
    },
    charts: {
      gauge: null,
      flowBar: null,
      indexTrend: null,
      stockTrend: null,
    },
  };

  function loadWatchlist() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
      if (Array.isArray(saved) && saved.length > 0) return saved;
    } catch (_) {}
    return [...DEFAULT_WATCHLIST];
  }

  function saveWatchlist() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.watchlist));
  }

  async function syncWatchlistToReview(action, code, name = "") {
    if (!REVIEW_API || !/^\d{6}$/.test(code)) return;
    try {
      await reviewFetch(`${REVIEW_API}/api/watchlist/sync-codes`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, symbol: code, name }),
      });
      if (window.parent && window.parent !== window) {
        window.parent.postMessage({ type: "intraday-watchlist-changed" }, getParentTargetOrigin());
      }
    } catch (_) {}
  }

  async function syncWatchlistFromReview() {
    if (!REVIEW_API) return;
    try {
      const res = await reviewFetch(`${REVIEW_API}/api/watchlist`);
      if (!res.ok) return;
      const data = await res.json();
      const items = (data.items || []).filter((it) => /^\d{6}$/.test(String(it.symbol || "")));
      if (!items.length) return;
      state.watchlist = items.map((it) => String(it.symbol));
      items.forEach((it) => {
        if (it.name) state.watchlistMap[it.symbol] = it.name;
      });
      saveWatchlist();
      if (!state.watchlist.includes(state.selectedStock)) {
        state.selectedStock = state.watchlist[0];
      }
      renderStockSelector();
      fetchWatchlist(true);
    } catch (_) {}
  }

  function fmtYi(val, withSign = true) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    const yi = Number(val) / 1e8;
    const sign = withSign && yi > 0 ? "+" : "";
    if (Math.abs(yi) >= 1) return `${sign}${yi.toFixed(2)}亿`;
    const wan = Number(val) / 1e4;
    return `${sign}${wan.toFixed(0)}万`;
  }

  function fmtVol(vol) {
    const n = Number(vol || 0);
    if (n >= 1e8) return `${(n / 1e8).toFixed(2)}亿手`;
    if (n >= 1e4) return `${(n / 1e4).toFixed(0)}万手`;
    return `${n.toFixed(0)}手`;
  }

  function fmtPct(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    const num = Number(val);
    return `${num > 0 ? "+" : ""}${num.toFixed(2)}%`;
  }

  function colorCls(val) {
    const num = Number(val);
    if (num > 0) return "up-text";
    if (num < 0) return "down-text";
    return "flat-text";
  }

  function showError(msg) {
    const el = document.getElementById("errorBanner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.classList.remove("hidden");
      el.textContent = msg;
    }
  }

  function initCharts() {
    state.charts.gauge = echarts.init(document.getElementById("sentimentGauge"));
    state.charts.flowBar = echarts.init(document.getElementById("flowBarChart"));
    state.charts.indexTrend = echarts.init(document.getElementById("indexTrendChart"));
    state.charts.stockTrend = echarts.init(document.getElementById("stockTrendChart"));
    window.addEventListener("resize", () => {
      Object.values(state.charts).forEach((c) => c && c.resize());
    });
  }

  function renderTopStatus(data) {
    const sessionEl = document.getElementById("sessionBadge");
    sessionEl.textContent = data.session.label;
    sessionEl.className = "badge " + (data.session.code === "trading" ? "badge-bull" : "badge-neutral");

    const sessionCode = data.session.code;
    const isClosed = sessionCode === "closed";
    const isNoon = sessionCode === "noon";
    const desiredMs =
      state.refreshMs === 0 || isClosed
        ? 0
        : isNoon
          ? Math.max(state.refreshMs, 120000)
          : state.refreshMs;
    if (desiredMs !== state.effectiveRefreshMs) {
      state.effectiveRefreshMs = desiredMs;
      resetTimer();
    }
    const freqHint = isClosed
      ? "（已收盘·自动静默）"
      : isNoon && state.refreshMs > 0
        ? "（午休降频120s）"
        : "";
    document.getElementById("lastUpdateText").textContent = `更新：${data.timestamp}${freqHint}`;

    const ch = data.channel_status;
    document.getElementById("activeChannelLabel").textContent = `当前：${ch.active_label}`;
    const dot = document.getElementById("activeChannelDot");
    dot.className = "dot " + (ch.active_role === "primary" ? "dot-ok" : "dot-warn");

    document.querySelectorAll("#modeSegmented button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === ch.mode);
    });

    const modeMap = { auto: "智能混动", primary: "同花顺 Fuyao", backup: "仅腾讯财经" };
    document.getElementById("channelModeTag").textContent = modeMap[ch.mode] || ch.mode;
  }

  function renderIndices(indices) {
    const container = document.getElementById("indicesGrid");
    container.innerHTML = indices
      .map((idx) => {
        const cls = colorCls(idx.pct);
        const activeCls = idx.code === state.selectedIndex ? " active" : "";
        return `
          <div class="index-card${activeCls}" data-code="${escapeHtml(idx.code)}" title="点击切换左图指数分时与5m信号">
            <div class="idx-head">
              <span class="idx-name">${escapeHtml(idx.name)}</span>
              <span class="idx-code">${escapeHtml(idx.code)}</span>
            </div>
            <div class="idx-price ${cls}">${idx.price.toFixed(2)}</div>
            <div class="idx-meta">
              <span class="${cls}">${fmtPct(idx.pct)} (${idx.change > 0 ? "+" : ""}${idx.change.toFixed(2)})</span>
              <span class="muted">${fmtYi(idx.amount, false)}</span>
            </div>
          </div>
        `;
      })
      .join("");
    container.querySelectorAll(".index-card").forEach((card) => {
      card.addEventListener("click", () => selectIndexTarget(card.dataset.code));
    });
  }

  function renderTopEtfs(etfs) {
    state.topEtfs = etfs || [];
    const grid = document.getElementById("etfGrid");
    const totalBadge = document.getElementById("etfTotalNetBadge");
    const basisHint = document.getElementById("etfBasisHint");

    if (!state.topEtfs.length) {
      grid.innerHTML = `<div class="muted">暂无 ETF 数据</div>`;
      return;
    }

    const totalNet = state.topEtfs.reduce((acc, item) => acc + Number(item.net_subscription || 0), 0);
    const totalCount = state.topEtfs.reduce((acc, item) => acc + Number(item.etf_count || 1), 0);
    totalBadge.textContent = `八大宽基合计 ${fmtYi(totalNet)}（共${totalCount}只）`;
    totalBadge.className = "badge " + (totalNet > 0 ? "badge-bull" : totalNet < 0 ? "badge-bear" : "badge-neutral");

    const basis = state.topEtfs[0].basis || "全市场同类ETF汇总";
    basisHint.textContent = `统计全市场 8 大宽基全部在市 ETF · 口径：${basis}（悬停看TOP3明细，点击看龙头分时）`;

    grid.innerHTML = state.topEtfs
      .map((etf, idx) => {
        const netCls = colorCls(etf.net_subscription);
        const pctCls = colorCls(etf.pct);
        const active = etf.code === state.selectedStock ? "active" : "";
        const cntTag = etf.etf_count ? `共${etf.etf_count}只` : `#${idx + 1}`;
        const top3Tip = (etf.top_constituents || [])
          .map((c) => `${c.name}(${c.code}) ${fmtYi(c.net_subscription)} / 额${fmtYi(c.amount, false)}`)
          .join("\n");
        const cardTip = `${etf.name} · 汇总 ${etf.etf_count || 1} 只ETF（龙头：${etf.leader_name || etf.code}）${top3Tip ? "\nTOP3贡献：\n" + top3Tip : ""}`;
        return `
          <div class="etf-card ${active}" data-code="${escapeHtml(etf.code)}" title="${escapeHtml(cardTip)}">
            <div class="etf-top">
              <span class="etf-name">${escapeHtml(etf.name)}</span>
              <span class="etf-rank">${cntTag}</span>
            </div>
            <div class="etf-net-row">
              <span class="etf-net-label">总净申购(估)</span>
              <span class="etf-net-val ${netCls}">${fmtYi(etf.net_subscription)}</span>
            </div>
            <div class="etf-meta">
              <span class="${pctCls}">${fmtPct(etf.pct)}</span>
              <span>总量 ${fmtVol(etf.volume)}</span>
              <span>总额 ${fmtYi(etf.amount, false)}</span>
            </div>
          </div>
        `;
      })
      .join("");

    grid.querySelectorAll(".etf-card").forEach((card) => {
      card.addEventListener("click", () => selectStockTarget(card.dataset.code, true));
    });

    renderStockSelector();
  }

  function renderStockSelector() {
    const sel = document.getElementById("stockTrendSelect");
    if (!sel) return;
    const wlOpts = state.watchlist
      .map((code) => `<option value="${escapeHtml(code)}">${escapeHtml(state.watchlistMap[code] || code)} (${escapeHtml(code)})</option>`)
      .join("");
    const etfOpts = state.topEtfs
      .filter((e) => !state.watchlist.includes(e.code))
      .map((e) => `<option value="${escapeHtml(e.code)}">${escapeHtml(e.leader_name || e.name)} (${escapeHtml(e.code)})</option>`)
      .join("");

    let extraOpt = "";
    const inWl = state.watchlist.includes(state.selectedStock);
    const inEtf = state.topEtfs.some((e) => e.code === state.selectedStock);
    if (!inWl && !inEtf && state.selectedStock) {
      const nm = (state.lastData?.stock_trend?.code === state.selectedStock && state.lastData.stock_trend.name) || state.selectedStock;
      extraOpt = `<optgroup label="当前查看"><option value="${escapeHtml(state.selectedStock)}">${escapeHtml(nm)} (${escapeHtml(state.selectedStock)})</option></optgroup>`;
    }

    sel.innerHTML = `
      ${extraOpt}
      ${wlOpts ? `<optgroup label="我的自选股">${wlOpts}</optgroup>` : ""}
      ${etfOpts ? `<optgroup label="八大宽基龙头 ETF">${etfOpts}</optgroup>` : ""}
    `;
    sel.value = state.selectedStock;
  }

  function selectStockTarget(code, shouldScroll = false) {
    if (!code) return;
    state.selectedStock = code;
    document.querySelectorAll(".wl-row").forEach((el) =>
      el.classList.toggle("active", el.dataset.code === code)
    );
    document.querySelectorAll(".etf-card").forEach((el) =>
      el.classList.toggle("active", el.dataset.code === code)
    );
    renderStockSelector();
    if (shouldScroll) {
      document.getElementById("intradaySection")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    fetchStockTrendOnly(code);
    runT0Scan(false);
  }

  function renderSentiment(analysis) {
    const badge = document.getElementById("regimeBadge");
    badge.textContent = analysis.regime;
    badge.className =
      "badge " +
      (analysis.score >= 57 ? "badge-bull" : analysis.score <= 43 ? "badge-bear" : "badge-warn");

    document.getElementById("regimeSummary").textContent = analysis.summary;

    const scoreColor =
      analysis.score >= 57 ? "#f24957" : analysis.score <= 43 ? "#1ec978" : "#f5a623";

    state.charts.gauge.setOption({
      series: [
        {
          type: "gauge",
          startAngle: 205,
          endAngle: -25,
          min: 0,
          max: 100,
          splitNumber: 5,
          radius: "95%",
          center: ["50%", "62%"],
          axisLine: {
            lineStyle: {
              width: 12,
              color: [
                [0.35, "#1ec978"],
                [0.65, "#f5a623"],
                [1, "#f24957"],
              ],
            },
          },
          pointer: {
            length: "56%",
            width: 4,
            itemStyle: { color: "#e6edf7" },
          },
          axisTick: { show: false },
          splitLine: { length: 8, lineStyle: { color: "#0b101b", width: 2 } },
          axisLabel: { distance: 14, color: "#8b9bb4", fontSize: 10 },
          detail: {
            valueAnimation: true,
            offsetCenter: [0, "28%"],
            fontSize: 26,
            fontWeight: 700,
            color: scoreColor,
            formatter: "{value}",
          },
          data: [{ value: analysis.score }],
        },
      ],
    });

    const dimsEl = document.getElementById("dimensionsList");
    dimsEl.innerHTML = analysis.dimensions
      .map((d) => {
        const barColor = d.score >= 57 ? "#f24957" : d.score <= 43 ? "#1ec978" : "#f5a623";
        return `
          <div class="dim-item">
            <div class="dim-top">
              <span>${escapeHtml(d.name)} <span class="muted">(${escapeHtml(d.weight)})</span></span>
              <strong style="color:${barColor}">${d.score}</strong>
            </div>
            <div class="dim-bar-bg">
              <div class="dim-bar-fill" style="width:${d.score}%;background:${barColor}"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderBreadthAndSignals(breadth, analysis, forecast) {
    document.getElementById("turnoverBadge").textContent = `两市成交：${fmtYi(breadth.total_turnover, false)}`;
    if (forecast) {
      const proj = Number(forecast.projected_turnover || 0);
      const projStr = proj >= 1e12 ? `${(proj / 1e12).toFixed(2)}万亿` : fmtYi(proj, false);
      document.getElementById("projectedTurnoverText").textContent = `预计全天 ${projStr}（进度 ${forecast.progress_pct}%）`;
      const vsEl = document.getElementById("vsYesterdayBadge");
      vsEl.textContent = forecast.label || "较昨日 --";
      const vs = forecast.vs_yesterday_pct;
      vsEl.className = "badge " + (vs > 2 ? "badge-bull" : vs < -2 ? "badge-bear" : "badge-neutral");
    }
    const hasExactLimits = Boolean(breadth.limit_exact) || !breadth.estimated;
    const limitUp = Number(breadth.limit_up || 0);
    const limitDown = Number(breadth.limit_down || 0);
    const brokenLimit = Number(breadth.broken_limit || 0);
    const sealRate = Number(breadth.seal_rate_pct || 0);

    const upLabelEl = document.getElementById("upLabel");
    const flatLabelEl = document.getElementById("flatLabel");
    const downLabelEl = document.getElementById("downLabel");
    if (hasExactLimits && (limitUp + limitDown + brokenLimit > 0)) {
      if (upLabelEl) upLabelEl.textContent = "涨停";
      if (flatLabelEl) flatLabelEl.textContent = "炸板";
      if (downLabelEl) downLabelEl.textContent = "跌停";
      document.getElementById("upCount").textContent = `${limitUp}家`;
      document.getElementById("flatCount").textContent = `${brokenLimit}家`;
      document.getElementById("downCount").textContent = `${limitDown}家`;
      const ecoTotal = Math.max(1, limitUp + brokenLimit + limitDown);
      const upPct = (limitUp / ecoTotal) * 100;
      const flatPct = (brokenLimit / ecoTotal) * 100;
      const downPct = Math.max(0, 100 - upPct - flatPct);
      document.getElementById("barUp").style.width = `${upPct.toFixed(1)}%`;
      document.getElementById("barFlat").style.width = `${flatPct.toFixed(1)}%`;
      document.getElementById("barDown").style.width = `${downPct.toFixed(1)}%`;
    } else {
      if (upLabelEl) upLabelEl.textContent = "上涨";
      if (flatLabelEl) flatLabelEl.textContent = "平盘";
      if (downLabelEl) downLabelEl.textContent = "下跌";
      const unit = breadth.estimated ? "项" : "家";
      document.getElementById("upCount").textContent = `${breadth.up}${unit}`;
      document.getElementById("flatCount").textContent = `${breadth.flat}${unit}`;
      document.getElementById("downCount").textContent = `${breadth.down}${unit}`;

      const total = Math.max(1, breadth.total || 1);
      const upPct = (breadth.up / total) * 100;
      const flatPct = (breadth.flat / total) * 100;
      const downPct = Math.max(0, 100 - upPct - flatPct);
      document.getElementById("barUp").style.width = `${upPct.toFixed(1)}%`;
      document.getElementById("barFlat").style.width = `${flatPct.toFixed(1)}%`;
      document.getElementById("barDown").style.width = `${downPct.toFixed(1)}%`;
    }

    document.getElementById("limitUp").textContent = hasExactLimits ? `${limitUp}` : "--";
    document.getElementById("limitDown").textContent = hasExactLimits ? `${limitDown}` : "--";
    const sealEl = document.getElementById("sealRate");
    if (sealEl) sealEl.textContent = hasExactLimits && sealRate > 0 ? `${sealRate.toFixed(1)}%` : "--";
    document.getElementById("styleLabel").textContent = analysis.style.label;

    const sigEl = document.getElementById("signalList");
    if (!analysis.signals.length) {
      sigEl.innerHTML = `<div class="muted">暂无显著盘中异动信号</div>`;
    } else {
      sigEl.innerHTML = analysis.signals
        .map(
          (s) => `
          <div class="signal-item ${escapeHtml(s.type)}">
            <div>
              <span class="signal-title">${escapeHtml(s.title)}</span>
              <span class="muted">${escapeHtml(s.detail)}</span>
            </div>
          </div>
        `
        )
        .join("");
    }
  }

  function renderFlowBreakdown(flow) {
    const s = flow.summary || {};
    const mainEl = document.getElementById("kpiMainFlow");
    mainEl.textContent = fmtYi(s.main);
    mainEl.className = `kpi-value ${colorCls(s.main)}`;

    const etfBreakdown = Array.isArray(s.etf_breakdown) ? s.etf_breakdown : [];
    const hasEtfRatio = s.etf_net_ratio !== null && s.etf_net_ratio !== undefined;
    const superEl = document.getElementById("kpiSuperFlow");
    if (hasEtfRatio) {
      superEl.textContent = fmtPct(s.etf_net_ratio);
      superEl.className = `kpi-value ${colorCls(s.etf_net_ratio)}`;
    } else if (s.super !== null && s.super !== undefined) {
      superEl.textContent = fmtYi(s.super);
      superEl.className = `kpi-value ${colorCls(s.super)}`;
    } else {
      superEl.textContent = "--";
      superEl.className = "kpi-value";
    }

    const badge15 = document.getElementById("recent15mBadge");
    if (s.has_intraday_series) {
      badge15.textContent = `近15分 ${fmtYi(s.recent_15m_delta)}`;
      badge15.className = "badge " + (s.recent_15m_delta > 0 ? "badge-bull" : s.recent_15m_delta < 0 ? "badge-bear" : "badge-neutral");
    } else {
      badge15.textContent = "等待累计";
      badge15.className = "badge badge-neutral";
    }

    document.getElementById("flowNote").textContent = s.note || "口径：腾讯全市场八大宽基 ETF 外内盘净申购估算（亿元）";

    const categories = etfBreakdown.length
      ? etfBreakdown.map((e) => e.category || e.code)
      : ["宽基合计(估)"];
    const rawVals = etfBreakdown.length
      ? etfBreakdown.map((e) => e.net_subscription)
      : [s.main];
    const vals = rawVals.map((v) => Number((Number(v || 0) / 1e8).toFixed(2)));
    state.charts.flowBar.setOption({
      grid: { top: 20, bottom: 32, left: 42, right: 12 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#172033",
        borderColor: "#233049",
        textStyle: { color: "#e6edf7", fontSize: 12 },
        valueFormatter: (v) => `${v > 0 ? "+" : ""}${v} 亿`,
      },
      xAxis: {
        type: "category",
        data: categories,
        axisLine: { lineStyle: { color: "#2a3954" } },
        axisLabel: { color: "#9eb0cc", fontSize: 10, interval: 0, rotate: etfBreakdown.length > 5 ? 18 : 0 },
      },
      yAxis: {
        type: "value",
        splitLine: { lineStyle: { color: "#1d283d", type: "dashed" } },
        axisLabel: { color: "#8b9bb4", fontSize: 11, formatter: "{value}亿" },
      },
      series: [
        {
          type: "bar",
          barWidth: etfBreakdown.length > 5 ? 18 : 28,
          data: vals.map((v) => ({
            value: v,
            itemStyle: {
              color: v >= 0 ? "#f24957" : "#1ec978",
              borderRadius: v >= 0 ? [4, 4, 0, 0] : [0, 0, 4, 4],
            },
          })),
          label: {
            show: true,
            position: "top",
            color: "#cbd5e1",
            fontSize: 10,
            formatter: ({ value }) => `${value > 0 ? "+" : ""}${value}`,
          },
        },
      ],
    });
  }

  function renderStockMicroBar(micro) {
    const bar = document.getElementById("stockMicroBar");
    if (!bar) return;
    if (!micro || !micro.available || !micro.summary) {
      const hint = micro?.summary?.detail || "暂无逐笔微观数据（腾讯逐笔接口暂未返回）";
      bar.innerHTML = `<span class="badge badge-neutral">逐笔透视</span><span class="muted">${escapeHtml(hint)}</span>`;
      return;
    }
    const s = micro.summary;
    const vCls =
      s.verdict_type === "bull"
        ? "badge-bull"
        : s.verdict_type === "bear"
        ? "badge-bear"
        : s.verdict_type === "warn"
        ? "badge-warn"
        : "badge-neutral";
    const rCls =
      s.recent_type === "bull"
        ? "up-text"
        : s.recent_type === "bear"
        ? "down-text"
        : "flat-text";
    const netCls = colorCls(s.net_bs_hands);
    const netSign = s.net_bs_hands > 0 ? "+" : "";
    const impCls = s.impact_ratio >= 1.25 ? "up-text" : s.impact_ratio <= 0.8 ? "down-text" : "flat-text";

    const zoneChips = (micro.zones || [])
      .slice(-4)
      .map((z) => {
        const isBuy = z.type === "hidden_buy";
        const cls = isBuy ? "buy" : "sell";
        const tag = `${z.start_time}-${z.end_time} ${z.label}`;
        return `<span class="micro-zone-chip ${cls}" title="${escapeHtml(z.reason)}">${escapeHtml(tag)}</span>`;
      })
      .join("");

    const tipSummary = s.has_l2
      ? `模式：${s.mode_label || "L2+逐笔"}｜累计L2资金(万)：主力 ${s.cum_main_wan >= 0 ? "+" : ""}${s.cum_main_wan}｜超大 ${s.cum_super_wan >= 0 ? "+" : ""}${s.cum_super_wan}｜大单 ${s.cum_large_wan >= 0 ? "+" : ""}${s.cum_large_wan}｜中单 ${s.cum_medium_wan >= 0 ? "+" : ""}${s.cum_medium_wan}｜小单 ${s.cum_small_wan >= 0 ? "+" : ""}${s.cum_small_wan}｜逐笔VWAP ${s.vwap}`
      : `模式：${s.mode_label || "腾讯逐笔"}｜3秒大额买单 ${s.big_buy_wan ?? 0}万 vs 大额卖单 ${s.big_sell_wan ?? 0}万｜逐笔VWAP ${s.vwap}`;

    const sizeKv = s.has_trade_counts
      ? `<span class="micro-kv" title="单笔平均成交手数：外盘B vs 内盘S">均手 <strong>B${s.avg_hands_buy}/S${s.avg_hands_sell}</strong></span>`
      : `<span class="micro-kv" title="3秒大额切片成交汇总：外盘大买 vs 内盘大卖">大单 <strong>B${s.big_buy_wan ?? 0}/S${s.big_sell_wan ?? 0}万</strong></span>`;

    const modeTag = s.mode_label
      ? `<span class="badge badge-info" style="font-size:10px;padding:1px 6px;" title="${escapeHtml(tipSummary)}">${escapeHtml(s.mode_label)}</span>`
      : "";

    bar.innerHTML = `
      ${modeTag}
      <span class="badge ${vCls}" title="${escapeHtml(tipSummary)}">${escapeHtml(s.verdict)}</span>
      <span class="micro-kv" title="3秒明细外盘(B) ${s.buy_hands}手 vs 内盘(S) ${s.sell_hands}手">净外盘 <strong class="${netCls}">${netSign}${s.net_bs_hands}手</strong></span>
      ${sizeKv}
      <span class="micro-kv" title="每变动0.01元消耗手数：跌耗>涨耗说明下方有被动托单垫着跌">冲击 <strong class="${impCls}">跌${s.down_impact}/涨${s.up_impact}</strong> (${escapeHtml(s.impact_hint)})</span>
      <span class="micro-kv"><strong class="${rCls}">${escapeHtml(s.recent_verdict)}</strong></span>
      ${zoneChips ? `<div class="micro-zones-inline">${zoneChips}</div>` : ""}
    `;
  }

  function renderResonanceChart(chartInst, subtitleEl, trend, flow, isStock, micro = null) {
    if (!trend || !chartInst) return;
    if (isStock) {
      renderStockMicroBar(micro);
    }
    const showMicro = Boolean(isStock && state.showMicroOverlay && micro && micro.available);
    const unitDiv = isStock ? 1e4 : 1e8;
    const unitName = isStock ? "万元" : "亿元";
    const mainLabel = isStock ? "该股净流(万)" : "宽基ETF净流(亿)";
    const superLabel = isStock ? "该股超大单(万)" : "超大单净流(亿)";

    const lastPt = trend.points[trend.points.length - 1];
    const latestStr = lastPt ? `${lastPt.price.toFixed(2)} (${fmtPct(lastPt.pct)})` : "--";
    subtitleEl.textContent = `${latestStr} · 昨收 ${trend.pre_close.toFixed(2)}`;

    const flowMap = new Map();
    ((flow && flow.series) || []).forEach((pt) => flowMap.set(pt.time, pt));

    const ptMap = new Map();
    trend.points.forEach((p) => ptMap.set(p.time, p));

    const times = FULL_TRADING_TIMES;
    let prevPrice = trend.pre_close;
    let maxDev = 0;
    const prices = [];
    const avgs = [];
    const volumes = [];

    for (const t of times) {
      const p = ptMap.get(t);
      if (p) {
        prices.push(p.price);
        avgs.push(p.avg);
        const dev = Math.abs(p.price - trend.pre_close);
        if (dev > maxDev) maxDev = dev;
        const isUp = p.price >= prevPrice;
        prevPrice = p.price;
        volumes.push({
          value: Number(p.volume || 0),
          itemStyle: {
            color: isUp ? "rgba(242, 73, 87, 0.78)" : "rgba(30, 201, 120, 0.78)",
          },
        });
      } else {
        prices.push(null);
        avgs.push(null);
        volumes.push(null);
      }
    }

    const pad = Math.max(maxDev * 1.15, trend.pre_close * 0.005);
    const yMin = Number((trend.pre_close - pad).toFixed(2));
    const yMax = Number((trend.pre_close + pad).toFixed(2));

    const mainFlow = times.map((t) => {
      const f = flowMap.get(t);
      return f ? Number((f.main / unitDiv).toFixed(2)) : null;
    });
    const superFlow = times.map((t) => {
      const f = flowMap.get(t);
      return f ? Number((f.super / unitDiv).toFixed(2)) : null;
    });

    // Build ECharts markPoint markers for today's >90% High-Sell / Low-Buy signals on this target
    const chartSignals = (state.todaySignals || []).filter((s) => s.code === trend.code);
    const signalMarks = chartSignals
      .map((s) => {
        // Align signal bar_time (e.g. 10:05) or triggered time (HH:MM) to the 241-min axis
        const hhmm = (s.bar_time && times.includes(s.bar_time))
          ? s.bar_time
          : (s.time && times.includes(s.time.slice(0, 5)) ? s.time.slice(0, 5) : null);
        if (!hhmm) return null;
        const isBuy = s.action_type === "buy";
        const yVal = ptMap.get(hhmm)?.price ?? Number(s.price || 0);
        return {
          name: `${s.action} ${s.win_rate}%`,
          coord: [hhmm, yVal],
          value: `${isBuy ? "吸" : "抛"}${s.win_rate}%`,
          symbol: "pin",
          symbolSize: 38,
          symbolRotate: isBuy ? 180 : 0,
          itemStyle: { color: isBuy ? "#f24957" : "#1ec978" },
          label: {
            color: "#fff",
            fontSize: 10,
            fontWeight: 700,
            rotate: isBuy ? 180 : 0,
          },
          tooltip: {
            formatter: () =>
              `<div style="font-weight:700;margin-bottom:3px;">${escapeHtml(s.time)} · ${escapeHtml(s.name)} ${escapeHtml(s.action)} (${escapeHtml(s.win_rate)}%)</div>` +
              `<div>触发价：<strong>${Number(s.price || 0).toFixed(2)}</strong></div>` +
              `<div>${escapeHtml(s.advice_text || "")}</div>`,
          },
        };
      })
      .filter(Boolean);

    // Microstructure high-concentration sweep / dump markers (compact triangles on price line)
    const microMarks = showMicro
      ? (micro.markers || [])
          .map((m) => {
            if (!times.includes(m.hhmm)) return null;
            const isBuy = m.type === "sweep_buy";
            const yVal = ptMap.get(m.hhmm)?.price ?? Number(m.price || 0);
            return {
              name: m.tag,
              coord: [m.hhmm, yVal],
              value: m.tag,
              symbol: "triangle",
              symbolSize: 11,
              symbolRotate: isBuy ? 0 : 180,
              symbolOffset: [0, isBuy ? 9 : -9],
              itemStyle: {
                color: isBuy ? "#fb7185" : "#34d399",
                borderColor: "#0b101b",
                borderWidth: 1,
              },
              label: { show: false },
              tooltip: {
                formatter: () =>
                  `<div style="font-weight:700;color:${isBuy ? "#fda4af" : "#6ee7b7"};margin-bottom:3px;">${isBuy ? "▲ 大单扫货异动" : "▼ 大单砸盘异动"}</div>` +
                  `<div>${escapeHtml(m.detail)}</div>`,
              },
            };
          })
          .filter(Boolean)
      : [];

    // Microstructure divergence background areas (markArea)
    const microAreas = showMicro
      ? (micro.zones || [])
          .map((z) => {
            const sIdx = times.indexOf(z.start_time);
            const eIdx = times.indexOf(z.end_time);
            if (sIdx < 0 || eIdx < 0) return null;
            const endCoord = eIdx === sIdx && eIdx + 1 < times.length ? times[eIdx + 1] : z.end_time;
            const isBuy = z.type === "hidden_buy";
            return [
              {
                name: z.label,
                xAxis: z.start_time,
                itemStyle: {
                  color: isBuy ? "rgba(242, 73, 87, 0.13)" : "rgba(30, 201, 120, 0.12)",
                  borderColor: isBuy ? "rgba(242, 73, 87, 0.42)" : "rgba(30, 201, 120, 0.40)",
                  borderWidth: 1,
                  borderType: "dashed",
                },
                label: {
                  show: true,
                  position: "insideTop",
                  distance: 3,
                  color: isBuy ? "#fda4af" : "#6ee7b7",
                  fontSize: 10,
                  fontWeight: 600,
                },
              },
              { xAxis: endCoord },
            ];
          })
          .filter(Boolean)
      : [];

    const microMinuteMap = showMicro ? micro.minute_map || {} : {};
    const microZonesList = showMicro ? micro.zones || [] : [];

    chartInst.setOption(
      {
        animation: false,
        axisPointer: {
          link: [{ xAxisIndex: "all" }],
          lineStyle: { color: "#4b6591", width: 1, type: "dashed" },
        },
        grid: [
          { top: 22, height: "58%", left: 56, right: 58 },
          { top: "73%", height: "19%", left: 56, right: 58 },
        ],
        tooltip: {
          trigger: "axis",
          axisPointer: { type: "cross" },
          backgroundColor: "#172033",
          borderColor: "#233049",
          textStyle: { color: "#e6edf7", fontSize: 12 },
          formatter: (params) => {
            if (!params || !params.length) return "";
            const t = params[0].axisValue;
            const pt = ptMap.get(t);
            const pctTag = pt ? ` <span class="${colorCls(pt.pct)}">(${fmtPct(pt.pct)})</span>` : "";
            const lines = [`<div style="font-weight:600;margin-bottom:4px;">${t}${pctTag}</div>`];
            params.forEach((p) => {
              if (p.value === null || p.value === undefined) return;
              const raw = typeof p.value === "object" ? p.value.value : p.value;
              if (raw === null || raw === undefined) return;
              let valStr = raw;
              if (p.seriesName === "分时成交量") {
                valStr = fmtVol(raw);
              } else if (p.seriesName.includes("净流") || p.seriesName.includes("超大单")) {
                valStr = `${Number(raw) > 0 ? "+" : ""}${raw} ${unitName}`;
              }
              lines.push(`<div>${p.marker}${p.seriesName}：<strong>${valStr}</strong></div>`);
            });

            if (showMicro && microMinuteMap[t]) {
              const mm = microMinuteMap[t];
              const msSum = micro.summary || {};
              const netSign = mm.net > 0 ? "+" : "";
              const dmSign = mm.dm > 0 ? "+" : "";
              const dsmSign = mm.dsm > 0 ? "+" : "";
              const bnSign = mm.bn > 0 ? "+" : "";
              lines.push(`<div style="border-top:1px dashed #2a3954;margin:5px 0 4px;padding-top:4px;font-size:11px;color:#cbd5e1;">`);
              if (msSum.has_trade_counts) {
                lines.push(
                  `<div>逐笔：外盘B <strong class="up-text">${mm.b}手</strong>(均${mm.ab}) / 内盘S <strong class="down-text">${mm.s}手</strong>(均${mm.as}) · 净 <strong class="${colorCls(mm.net)}">${netSign}${mm.net}</strong></div>`
                );
              } else {
                lines.push(
                  `<div>逐笔(${escapeHtml(msSum.mode_label || "腾讯")})：外盘B <strong class="up-text">${mm.b}手</strong> / 内盘S <strong class="down-text">${mm.s}手</strong> · 净 <strong class="${colorCls(mm.net)}">${netSign}${mm.net}手</strong></div>`
                );
              }
              if (msSum.has_l2) {
                lines.push(
                  `<div>本分L2Δ：主力 <strong class="${colorCls(mm.dm)}">${dmSign}${mm.dm}万</strong>(超${mm.dsu >= 0 ? "+" : ""}${mm.dsu}/大${mm.dl >= 0 ? "+" : ""}${mm.dl}) · 小单 <strong class="${colorCls(mm.dsm)}">${dsmSign}${mm.dsm}万</strong></div>`
                );
              } else if (mm.bn) {
                lines.push(
                  `<div>本分大额切片净额：<strong class="${colorCls(mm.bn)}">${bnSign}${mm.bn}万</strong></div>`
                );
              }
              if (mm.z) {
                const matchedZone = microZonesList.find((z) => t >= z.start_time && t <= z.end_time);
                const zColor = mm.zt === "hidden_buy" ? "#fda4af" : "#6ee7b7";
                lines.push(
                  `<div style="margin-top:3px;color:${zColor};font-weight:600;">${mm.zt === "hidden_buy" ? "★" : "▼"} ${escapeHtml(mm.z)}${matchedZone ? `：${escapeHtml(matchedZone.reason)}` : ""}</div>`
                );
              }
              lines.push(`</div>`);
            }
            return lines.length > 1 ? lines.join("") : "";
          },
        },
        xAxis: [
          {
            type: "category",
            gridIndex: 0,
            data: times,
            boundaryGap: false,
            axisLine: { lineStyle: { color: "#2a3954" } },
            axisLabel: { show: false },
            axisTick: { show: false },
          },
          {
            type: "category",
            gridIndex: 1,
            data: times,
            boundaryGap: false,
            axisLine: { lineStyle: { color: "#2a3954" } },
            axisLabel: {
              color: "#8b9bb4",
              fontSize: 11,
              interval: (idx, val) => ["09:30", "10:30", "11:30", "14:00", "15:00"].includes(val),
            },
          },
        ],
        yAxis: [
          {
            type: "value",
            gridIndex: 0,
            min: yMin,
            max: yMax,
            splitLine: { lineStyle: { color: "#1d283d", type: "dashed" } },
            axisLabel: { color: "#9eb0cc", fontSize: 11 },
          },
          {
            type: "value",
            gridIndex: 0,
            name: unitName,
            nameTextStyle: { color: "#8b9bb4", fontSize: 10 },
            splitLine: { show: false },
            axisLabel: { color: "#8b9bb4", fontSize: 11 },
          },
          {
            type: "value",
            gridIndex: 1,
            splitNumber: 2,
            splitLine: { lineStyle: { color: "#1d283d", type: "dashed" } },
            axisLabel: {
              color: "#8b9bb4",
              fontSize: 10,
              formatter: (v) => (v >= 1e4 ? `${(v / 1e4).toFixed(0)}万` : `${v}`),
            },
          },
        ],
        series: [
          {
            name: `${trend.name}分时`,
            type: "line",
            xAxisIndex: 0,
            yAxisIndex: 0,
            showSymbol: false,
            lineStyle: { color: "#38bdf8", width: 2 },
            areaStyle: {
              color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                { offset: 0, color: "rgba(56, 189, 248, 0.18)" },
                { offset: 1, color: "rgba(56, 189, 248, 0.0)" },
              ]),
            },
            markLine: {
              silent: true,
              symbol: "none",
              lineStyle: { color: "#64748b", type: "dashed", width: 1 },
              data: [{ yAxis: trend.pre_close }],
            },
            markArea: {
              silent: true,
              data: microAreas,
            },
            markPoint: {
              data: [...microMarks, ...signalMarks],
            },
            data: prices,
          },
          {
            name: "分时均价",
            type: "line",
            xAxisIndex: 0,
            yAxisIndex: 0,
            showSymbol: false,
            lineStyle: { color: "#f5a623", width: 1.2, type: "dashed" },
            data: avgs,
          },
          {
            name: mainLabel,
            type: "line",
            xAxisIndex: 0,
            yAxisIndex: 1,
            showSymbol: false,
            connectNulls: true,
            lineStyle: { color: "#f24957", width: 2 },
            data: mainFlow,
          },
          ...(superFlow.some((v) => v !== null && v !== undefined && Number(v) !== 0)
            ? [
                {
                  name: superLabel,
                  type: "line",
                  xAxisIndex: 0,
                  yAxisIndex: 1,
                  showSymbol: false,
                  connectNulls: true,
                  lineStyle: { color: "#a855f7", width: 1.5, type: "dotted" },
                  data: superFlow,
                },
              ]
            : []),
          {
            name: "分时成交量",
            type: "bar",
            xAxisIndex: 1,
            yAxisIndex: 2,
            barMaxWidth: 4,
            data: volumes,
          },
        ],
      },
      true
    );
  }

  async function selectIndexTarget(code) {
    if (!code || !CORE_INDEX_NAMES[code]) return;
    state.selectedIndex = code;
    const sel = document.getElementById("indexTrendSelect");
    if (sel) sel.value = code;
    document.querySelectorAll(".index-card").forEach((c) => {
      c.classList.toggle("active", c.dataset.code === code);
    });
    if (state.indexTrendAbort) state.indexTrendAbort.abort();
    state.indexTrendAbort = new AbortController();
    const subEl = document.getElementById("indexTrendSubtitle");
    if (subEl) subEl.textContent = "加载指数分时中...";
    try {
      const res = await localFetch(`/api/trend?index_code=${encodeURIComponent(code)}`, {
        signal: state.indexTrendAbort.signal,
      });
      if (!res.ok) throw new Error("指数分时拉取失败");
      const data = await res.json();
      if (state.lastData) {
        state.lastData.index_trend = data.trend;
      }
      renderResonanceChart(
        state.charts.indexTrend,
        subEl,
        data.trend,
        state.lastData?.flow || null,
        false
      );
      runT0Scan(true);
    } catch (err) {
      if (err.name !== "AbortError") showError(`指数分时切换异常：${err.message}`);
    }
  }

  function renderChannels(chStatus) {
    const cardsEl = document.getElementById("channelCards");
    cardsEl.innerHTML = chStatus.channels
      .map((c) => {
        const isActive = c.name === chStatus.active_channel;
        const dotCls = c.ok ? (c.in_cooldown ? "dot-warn" : "dot-ok") : "dot-err";
        const statusText = c.in_cooldown
          ? `冷却中(${c.cooldown_remaining_s}s)`
          : c.ok
          ? `正常 · ${c.latency_ms}ms`
          : `异常`;
        return `
          <div class="ch-card ${isActive ? "active" : ""}">
            <div class="ch-top">
              <span class="ch-name"><span class="dot ${dotCls}" style="margin-right:6px;"></span>${escapeHtml(c.label)}</span>
              <span class="badge ${isActive ? "badge-info" : "badge-neutral"}">${isActive ? "生效中" : escapeHtml(statusText)}</span>
            </div>
            <div class="ch-meta">
              <span>状态：${escapeHtml(statusText)}</span>
              <span>成功 ${c.success_count} / 失败 ${c.error_count}</span>
            </div>
            ${c.last_error ? `<div class="down-text" style="font-size:11px;margin-top:4px;">最近错误：${escapeHtml(c.last_error)}</div>` : ""}
          </div>
        `;
      })
      .join("");

    const logs = chStatus.events || [];
    const logEl = document.getElementById("eventLogList");
    logEl.innerHTML = logs.length
      ? logs.map((e) => `<li><strong>${escapeHtml(e.time)}</strong> · ${escapeHtml(e.message)}</li>`).join("")
      : `<li>暂无切换事件，主通道稳定运行中</li>`;
  }

  async function fetchStockTrendOnly(stockCode) {
    if (state.stockTrendAbort) state.stockTrendAbort.abort();
    state.stockTrendAbort = new AbortController();
    const subEl = document.getElementById("stockTrendSubtitle");
    subEl.textContent = "加载个股/ETF分时中...";
    try {
      const res = await localFetch(`/api/trend?index_code=${encodeURIComponent(stockCode)}`, {
        signal: state.stockTrendAbort.signal,
      });
      if (!res.ok) throw new Error("个股分时拉取失败");
      const data = await res.json();
      if (state.lastData) {
        state.lastData.stock_trend = data.trend;
        state.lastData.stock_flow = data.trend_flow;
        state.lastData.stock_microstructure = data.microstructure || null;
      }
      renderResonanceChart(state.charts.stockTrend, subEl, data.trend, data.trend_flow, true, data.microstructure || null);
      renderStockSelector();
    } catch (err) {
      if (err.name !== "AbortError") showError(`个股分时切换异常：${err.message}`);
    }
  }

  async function fetchDashboard(force = false) {
    if (state.dashboardAbort) state.dashboardAbort.abort();
    state.dashboardAbort = new AbortController();
    try {
      const url = `/api/dashboard?index_code=${encodeURIComponent(state.selectedIndex)}&stock_code=${encodeURIComponent(
        state.selectedStock
      )}&sector_limit=10${force ? "&force=true" : ""}`;
      const res = await localFetch(url, { signal: state.dashboardAbort.signal });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "拉取行情失败");
      }
      const data = await res.json();
      state.lastData = data;
      showError("");
      renderTopStatus(data);
      renderIndices(data.indices);
      renderTopEtfs(data.top_etfs);
      renderSentiment(data.analysis);
      renderBreadthAndSignals(data.breadth, data.analysis, data.turnover_forecast);
      renderFlowBreakdown(data.flow);
      checkIntradayAlerts(data);
      renderResonanceChart(
        state.charts.indexTrend,
        document.getElementById("indexTrendSubtitle"),
        data.index_trend,
        data.flow,
        false
      );
      renderResonanceChart(
        state.charts.stockTrend,
        document.getElementById("stockTrendSubtitle"),
        data.stock_trend,
        data.stock_flow,
        true,
        data.stock_microstructure || null
      );
      renderChannels(data.channel_status);
    } catch (err) {
      if (err.name !== "AbortError") {
        showError(`数据拉取异常：${err.message}`);
      }
    }
  }

  async function fetchWatchlist(force = false) {
    const tbody = document.getElementById("watchlistBody");
    if (!state.watchlist.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted">暂无自选股，请在右上角输入6位股票代码添加</td></tr>`;
      renderStockSelector();
      return;
    }
    if (state.watchlistAbort) state.watchlistAbort.abort();
    state.watchlistAbort = new AbortController();
    try {
      const url = `/api/watchlist?codes=${encodeURIComponent(state.watchlist.join(","))}${
        force ? "&force=true" : ""
      }`;
      const res = await localFetch(url, { signal: state.watchlistAbort.signal });
      if (!res.ok) throw new Error("自选股拉取失败");
      const data = await res.json();
      if (!data.items.length) {
        tbody.innerHTML = `<tr><td colspan="8" class="muted">未查询到有效自选股行情</td></tr>`;
        return;
      }
      data.items.forEach((item) => {
        state.watchlistMap[item.code] = item.name;
      });
      renderStockSelector();

      tbody.innerHTML = data.items
        .map(
          (item) => `
        <tr class="wl-row ${item.code === state.selectedStock ? "active" : ""}" data-code="${escapeHtml(item.code)}">
          <td><strong>${escapeHtml(item.name)}</strong> <span class="muted">${escapeHtml(item.code)}</span></td>
          <td class="num ${colorCls(item.pct)}">${item.price.toFixed(2)}</td>
          <td class="num ${colorCls(item.pct)}">${fmtPct(item.pct)}</td>
          <td class="num">${item.turnover_rate.toFixed(2)}%</td>
          <td class="num">${fmtYi(item.amount, false)}</td>
          <td class="num ${colorCls(item.main_net)}">${fmtYi(item.main_net)}</td>
          <td class="num ${colorCls(item.main_ratio)}">${fmtPct(item.main_ratio)}</td>
          <td class="num">
            <button class="view-btn" data-code="${escapeHtml(item.code)}">分时</button>
            <button class="del-btn" data-code="${escapeHtml(item.code)}">移除</button>
          </td>
        </tr>
      `
        )
        .join("");

      tbody.querySelectorAll(".wl-row").forEach((row) => {
        row.addEventListener("click", (e) => {
          if (e.target.classList.contains("del-btn")) return;
          selectStockTarget(row.dataset.code, true);
        });
      });

      tbody.querySelectorAll(".del-btn").forEach((btn) => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const code = btn.dataset.code;
          state.watchlist = state.watchlist.filter((c) => c !== code);
          saveWatchlist();
          syncWatchlistToReview("remove", code);
          if (state.selectedStock === code && state.watchlist.length) {
            selectStockTarget(state.watchlist[0], false);
          }
          fetchWatchlist();
        });
      });
    } catch (_) {}
  }

  async function fetchFuyaoPulse(force = false) {
    if (state.pulseAbort) state.pulseAbort.abort();
    state.pulseAbort = new AbortController();
    try {
      const res = await localFetch(`/api/fuyao/pulse?force=${force}`, { signal: state.pulseAbort.signal });
      if (!res.ok) return;
      const data = await res.json();
      renderFuyaoPulse(data);
    } catch (_) {}
  }

  function renderFuyaoPulse(data) {
    const badgesEl = document.getElementById("fuyaoPulseBadges");
    const ladderEl = document.getElementById("fuyaoLadderBox");
    const anomEl = document.getElementById("fuyaoAnomalyList");
    if (!badgesEl || !ladderEl || !anomEl) return;

    if (!data || !data.enabled) {
      badgesEl.innerHTML = `<span class="badge badge-neutral">未配置 Fuyao Key</span>`;
      ladderEl.innerHTML = `<div class="muted">请在 config.json 配置 fuyao_api_key</div>`;
      anomEl.innerHTML = `<div class="muted">-</div>`;
      return;
    }

    const st = data.stats || {};
    const badges = [
      `<span class="badge badge-bull">涨停 ${st.limit_up ?? 0}</span>`,
      `<span class="badge badge-bear">跌停 ${st.limit_down ?? 0}</span>`,
      `<span class="badge badge-neutral">炸板 ${st.broken_limit ?? 0}</span>`,
      `<span class="badge badge-info">封板率 ${Number(st.seal_rate_pct || 0).toFixed(1)}%</span>`,
      `<span class="badge badge-bull">最高 ${st.max_board ?? 0} 板</span>`,
    ];
    if (data.paused_reason || data.stale) {
      const hasAge = data.cache_age_sec !== null && data.cache_age_sec !== undefined;
      const ageSec = hasAge ? Number(data.cache_age_sec) : NaN;
      let ageText = "";
      if (Number.isFinite(ageSec) && ageSec >= 0) {
        const roundedSec = Math.max(1, Math.round(ageSec / 5) * 5);
        ageText = roundedSec < 60 ? `${roundedSec}秒前` : `${Math.max(1, Math.round(ageSec / 60))}分钟前`;
      }
      badges.push(
        `<span class="badge badge-neutral" title="${escapeHtml(data.paused_reason || data.error || "使用缓存")}">已降级/缓存${ageText ? `（${ageText}）` : ""}</span>`
      );
    }
    badgesEl.innerHTML = badges.join("");

    const ladder = data.ladder || [];
    if (!ladder.length) {
      ladderEl.innerHTML = `<div class="muted">当前暂无连板/涨停梯队数据</div>`;
    } else {
      const groups = new Map();
      ladder.forEach((item) => {
        const key = item.continue_day_cnt >= 2 ? `${item.continue_day_cnt}连板` : "首板(封单前8)";
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(item);
      });
      ladderEl.innerHTML = Array.from(groups.entries())
        .map(
          ([lvl, arr]) => `
        <div class="ladder-row">
          <span class="ladder-level">${escapeHtml(lvl)}</span>
          <div class="ladder-pills">
            ${arr
              .map(
                (s) =>
                  `<span class="ladder-pill" data-code="${escapeHtml(s.code)}" title="${escapeHtml(s.reason || "")}｜封单 ${escapeHtml(fmtYi(s.seal_money, false))}｜${escapeHtml(s.limit_up_time)}"><b>${escapeHtml(s.name)}</b> <span class="muted">${escapeHtml(s.code)}</span></span>`
              )
              .join("")}
          </div>
        </div>`
        )
        .join("");
      ladderEl.querySelectorAll(".ladder-pill").forEach((el) => {
        el.addEventListener("click", () => selectStockTarget(el.dataset.code, true));
      });
    }

    const anomalies = data.anomalies || [];
    if (!anomalies.length) {
      anomEl.innerHTML = `<div class="muted">当前暂无盘中异动原因播报</div>`;
    } else {
      anomEl.innerHTML = anomalies
        .map(
          (a) => `
        <div class="anomaly-item" data-code="${escapeHtml(a.code)}" title="点击切换右图看分时与逐笔">
          <div class="anomaly-head"><strong>${escapeHtml(a.name)} <span class="muted">${escapeHtml(a.code)}</span></strong><span class="badge badge-info">看分时</span></div>
          <div class="anomaly-text">${escapeHtml(a.summary || a.content || "")}</div>
        </div>`
        )
        .join("");
      anomEl.querySelectorAll(".anomaly-item").forEach((el) => {
        el.addEventListener("click", () => selectStockTarget(el.dataset.code, true));
      });
    }
  }

  async function refreshAll(force = false) {
    const jobs = [fetchDashboard(force), fetchWatchlist(force), fetchFuyaoPulse(force)];
    if (force) {
      jobs.push(fetchNews());
      jobs.push(runT0Scan(true));
    }
    await Promise.all(jobs);
  }

  let _sharedAudioCtx = null;
  function _getAudioCtx() {
    const Ctor = window.AudioContext || window.webkitAudioContext;
    if (!Ctor) return null;
    if (!_sharedAudioCtx || _sharedAudioCtx.state === "closed") {
      _sharedAudioCtx = new Ctor();
    }
    if (_sharedAudioCtx.state === "suspended") {
      _sharedAudioCtx.resume().catch(() => {});
    }
    return _sharedAudioCtx;
  }

  function _pruneAlertCooldown(now = Date.now()) {
    const keys = Object.keys(state.alertCooldown);
    if (keys.length <= 120) {
      for (const k of keys) {
        if (!k.startsWith("t0_") && now - state.alertCooldown[k] >= 600000) {
          delete state.alertCooldown[k];
        }
      }
      return;
    }
    for (const k of keys) {
      if (!k.startsWith("t0_") && now - state.alertCooldown[k] >= 600000) {
        delete state.alertCooldown[k];
      }
    }
    const remaining = Object.keys(state.alertCooldown);
    if (remaining.length > 200) {
      remaining
        .sort((a, b) => state.alertCooldown[a] - state.alertCooldown[b])
        .slice(0, remaining.length - 150)
        .forEach((k) => delete state.alertCooldown[k]);
    }
  }

  function playBeep(isBull = true) {
    try {
      const ctx = _getAudioCtx();
      if (!ctx) return;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = isBull ? 880 : 440;
      gain.gain.value = 0.08;
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.18);
    } catch (_) {}
  }

  function showToast(title, detail, type = "info") {
    const box = document.getElementById("toastContainer");
    if (!box) return;
    const safeType = ["info", "warn", "bull", "bear"].includes(type) ? type : "info";
    const el = document.createElement("div");
    el.className = `toast ${safeType}`;
    el.innerHTML = `<div style="font-weight:700;margin-bottom:2px;">${escapeHtml(title)}</div><div class="muted">${escapeHtml(detail)}</div>`;
    box.prepend(el);
    setTimeout(() => el.remove(), 6500);
  }

  function fireAlert(key, title, detail, type = "warn", isBull = true) {
    const now = Date.now();
    _pruneAlertCooldown(now);
    if (state.alertCooldown[key] && now - state.alertCooldown[key] < 300000) return;
    state.alertCooldown[key] = now;
    showToast(title, detail, type);
    playBeep(isBull);
  }

  function checkIntradayAlerts(data) {
    if (!state.alertsEnabled || !data) return;
    const score = Number(data.analysis?.score || 50);
    const recent15m = Number(data.flow?.summary?.recent_15m_delta || 0) / 1e8;

    if (score >= 75) {
      fireAlert("bull_high", "多头强势预警", `当前多空情绪分达 ${score}（${data.analysis.regime}），做多情绪高涨`, "bull", true);
    } else if (score <= 30) {
      fireAlert("bear_low", "空头风险预警", `当前多空情绪分跌至 ${score}（${data.analysis.regime}），注意风控`, "bear", false);
    }

    if (recent15m >= 5) {
      fireAlert("flow_surge", "宽基ETF资金急拉", `近15分钟八大宽基ETF净申购变化 +${recent15m.toFixed(1)} 亿元`, "bull", true);
    } else if (recent15m <= -5) {
      fireAlert("flow_dump", "宽基ETF资金撤离", `近15分钟八大宽基ETF净卖出变化 ${recent15m.toFixed(1)} 亿元`, "bear", false);
    }
  }

  function exportReviewMarkdown() {
    const d = state.lastData;
    if (!d) {
      alert("暂无可导出的数据，请稍候再试");
      return;
    }
    const dateStr = (d.timestamp || "").slice(0, 10) || "today";
    const fc = d.turnover_forecast || {};
    const idxLines = (d.indices || [])
      .map((i) => `| ${i.name} (${i.code}) | ${i.price.toFixed(2)} | ${fmtPct(i.pct)} | ${fmtYi(i.amount, false)} |`)
      .join("\n");

    const t0Lines = (state.todaySignals || []).length
      ? (state.todaySignals || [])
          .map(
            (s) =>
              `| ${s.time} | ${s.name} (${s.code}) | ${s.action} | ${s.win_rate}% | ${Number(s.price || 0).toFixed(2)} | ${s.advice_text || "-"} |`
          )
          .join("\n")
      : "| - | 本日未触发高置信度 T+0 信号 | - | - | - | - |";

    const md = [
      `# A股当日多空与资金复盘 (${d.timestamp})`,
      ``,
      `## 一、多空情绪与量能总览`,
      `- **交易状态**：${d.session?.label || "-"}`,
      `- **多空综合评分**：**${d.analysis?.score}**（${d.analysis?.regime}）— ${d.analysis?.summary}`,
      `- **涨停生态**：涨停 ${d.breadth?.limit_up ?? 0} 家 / 炸板 ${d.breadth?.broken_limit ?? 0} 家 / 跌停 ${d.breadth?.limit_down ?? 0} 家${d.breadth?.seal_rate_pct ? `（封板率 ${d.breadth.seal_rate_pct}%）` : ""}`,
      `- **两市成交额**：当前 ${fmtYi(d.breadth?.total_turnover, false)}｜预计全天 ${fmtYi(fc.projected_turnover, false)}（${fc.label || "-"}）`,
      `- **八大宽基 ETF 净申购(估)**：${fmtYi(d.flow?.summary?.main)}${d.flow?.summary?.etf_net_ratio != null ? `（整体净占比 ${fmtPct(d.flow.summary.etf_net_ratio)}）` : ""}`,
      `- **市场风格**：${d.analysis?.style?.label || "-"}`,
      ``,
      `## 二、核心指数表现`,
      `| 指数 | 现价 | 涨跌幅 | 成交额 |`,
      `| --- | ---: | ---: | ---: |`,
      idxLines,
      ``,
      `## 三、八大宽基 ETF 全市场总净申购额`,
      `| 宽基 | 覆盖只数 | 龙头代表 | 涨跌幅 | 总净申购(估) | 总成交额 |`,
      `| --- | ---: | --- | ---: | ---: | ---: |`,
      (d.top_etfs || [])
        .map(
          (e) =>
            `| ${e.category || "-"} | ${e.etf_count || 1}只 | ${e.leader_name || e.name} (${e.code}) | ${fmtPct(e.pct)} | ${fmtYi(e.net_subscription)} | ${fmtYi(e.amount, false)} |`
        )
        .join("\n"),
      ``,
      `## 四、本日 5m 高抛低吸信号记录`,
      `| 时间 | 标的 | 方向 | 胜率/概率 | 触发价 | 建议点位 |`,
      `| --- | --- | --- | ---: | ---: | --- |`,
      t0Lines,
      ``,
    ].join("\n");

    if (REVIEW_API) {
      const targetIso = /^\d{4}-\d{2}-\d{2}$/.test(dateStr) ? dateStr : new Date().toISOString().slice(0, 10);
      reviewFetch(`${REVIEW_API}/api/notes/${targetIso}/append`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: md, section_title: "盘中盯盘快照" }),
      })
        .then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          showToast("已写入今日复盘日记", `已追加至 ${targetIso} 复盘日记，切到盘后复盘即可查看`, "info");
          if (window.parent && window.parent !== window) {
            window.parent.postMessage({ type: "note-appended", date: targetIso }, getParentTargetOrigin());
          }
        })
        .catch(() => {
          const blob = new Blob([md], { type: "text/markdown;charset=utf-8;" });
          const a = document.createElement("a");
          a.href = URL.createObjectURL(blob);
          a.download = `A股复盘_${dateStr}.md`;
          a.click();
          URL.revokeObjectURL(a.href);
          showToast("复盘快照已导出", `已下载 A股复盘_${dateStr}.md`, "info");
        });
      return;
    }

    const blob = new Blob([md], { type: "text/markdown;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `A股复盘_${dateStr}.md`;
    a.click();
    URL.revokeObjectURL(a.href);
    showToast("复盘快照已导出", `已下载 A股复盘_${dateStr}.md`, "info");
  }

  function formatGbdtTooltip(gbdtStatus, liveEval) {
    if (!gbdtStatus || !gbdtStatus.ready) return "";
    const parts = [];
    const m = gbdtStatus.metrics || {};
    if (m.auc != null) parts.push(`AUC:${Number(m.auc).toFixed(3)}`);
    if (m.top20_precision != null) parts.push(`Top20%:${(Number(m.top20_precision) * 100).toFixed(1)}%`);
    if (m.pass_precision != null) parts.push(`过阈胜率:${(Number(m.pass_precision) * 100).toFixed(1)}%(${m.pass_count ?? 0})`);
    const st = gbdtStatus.side_thresholds;
    if (st && st.buy != null && st.sell != null) {
      parts.push(`阈值 吸${Math.round(Number(st.buy) * 100)}%/抛${Math.round(Number(st.sell) * 100)}%`);
    } else if (gbdtStatus.pass_threshold != null) {
      parts.push(`阈值:${Math.round(Number(gbdtStatus.pass_threshold) * 100)}%`);
    }
    if (liveEval && liveEval.evaluated > 0) {
      const hr = liveEval.hit_rate_pct != null ? `${liveEval.hit_rate_pct}%` : "--";
      const ar = liveEval.avg_ret_pct != null ? `${liveEval.avg_ret_pct >= 0 ? "+" : ""}${liveEval.avg_ret_pct}%` : "--";
      parts.push(`30d实盘:${hr} 均${ar}(${liveEval.evaluated}笔)`);
    }
    if (gbdtStatus.trained_at) parts.push(`训练:${gbdtStatus.trained_at}`);
    return parts.join(" | ");
  }

  function renderAiStatus(aiStatus, gbdtStatus, liveEval) {
    const badge = document.getElementById("aiEngineBadge");
    if (badge) {
      const gbdtTip = formatGbdtTooltip(gbdtStatus, liveEval);
      if (aiStatus && aiStatus.cloud_configured) {
        badge.textContent = `云端LLM: ${aiStatus.cloud_model}`;
        badge.className = "badge badge-bull";
        badge.title = `工作台统一云端 LLM (${aiStatus.cloud_provider})${gbdtTip ? ` · GBDT: ${gbdtTip}` : ""}`;
      } else if (aiStatus && aiStatus.ollama_online) {
        badge.textContent = `Ollama: ${aiStatus.model}`;
        badge.className = "badge badge-bull";
        if (gbdtTip) badge.title = `GBDT: ${gbdtTip}`;
      } else if (gbdtStatus && gbdtStatus.ready) {
        badge.textContent = "GBDT T+0 在线";
        badge.className = "badge badge-bull";
        badge.title = gbdtTip || "models/gbdt_t0.json";
      } else {
        badge.textContent = "内置极速引擎 (GBDT待训练)";
        badge.className = "badge badge-info";
      }
    }
  }

  function playDoubleAlertBeep(isBuy = true) {
    try {
      const ctx = _getAudioCtx();
      if (!ctx) return;
      [0, 0.22].forEach((delay, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "triangle";
        osc.frequency.value = isBuy ? (idx === 0 ? 784 : 1046) : (idx === 0 ? 523 : 392);
        gain.gain.value = 0.12;
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(ctx.currentTime + delay);
        osc.stop(ctx.currentTime + delay + 0.18);
      });
    } catch (_) {}
  }

  function renderT0HeaderBadge(elId, sig, tagLabel, gbdtReady) {
    const el = document.getElementById(elId);
    if (!el) return;
    const trading = isTradingSessionNow();
    if (!sig) {
      el.innerHTML = `<span class="badge badge-neutral">${trading ? "5m 监控中" : "休市暂停"}</span>`;
      return;
    }
    const ind = sig.indicators || {};
    const gbdt = sig.gbdt || null;
    const gbdtTip = gbdt && gbdt.in_candidate && gbdt.prob_pct != null
      ? ` | GBDT:${gbdt.prob_pct}%`
      : "";
    const indTip = `BOLL:${ind.boll_pos_pct ?? "--"}% | RSI6:${ind.rsi6 ?? "--"} | J:${ind.kdj_j ?? "--"} | 量比:${ind.vol_ratio ?? "--"}${gbdtTip}`;

    // Only display live signal & suggested price levels when qualified
    if (!sig.alert_now) {
      let idleLabel = trading
        ? (gbdtReady ? "5m 监控中（共振+GBDT）" : "5m 监控中（>90%触发）")
        : "休市 · 暂停扫描";
      if (trading && gbdt && gbdt.in_candidate && gbdt.passed === false && gbdt.prob_pct != null) {
        idleLabel = `5m 候选中 · GBDT已过滤(${gbdt.prob_pct}%)`;
      }
      el.innerHTML = `<span class="badge badge-neutral" title="${escapeHtml(tagLabel)} ${escapeHtml(indTip)}">${escapeHtml(idleLabel)}</span>`;
      return;
    }

    const isBuy = sig.action_type === "buy";
    const cls = isBuy ? "buy" : "sell";
    const lv = sig.levels || {};
    const zoneLabel = isBuy ? "建议低吸" : "建议高抛";
    const zonePrice = isBuy ? (lv.low_buy_zone || Number(sig.price || 0).toFixed(2)) : (lv.high_sell_zone || Number(sig.price || 0).toFixed(2));
    const reasonText = (sig.reasons || []).join("；") || indTip;

    el.innerHTML = `
      <span class="t0-live-chip ${cls}" title="${escapeHtml(reasonText)} | ${escapeHtml(indTip)}">
        <span>⚡ ${escapeHtml(sig.action)} ${escapeHtml(sig.win_rate)}%</span>
        <span class="t0-zone">${zoneLabel} ${escapeHtml(zonePrice)}</span>
      </span>
    `;
  }

  function renderT0InlineHistory(elId, rows, isIm) {
    const el = document.getElementById(elId);
    if (!el) return;
    if (!rows || !rows.length) {
      el.innerHTML = "";
      return;
    }
    el.innerHTML = rows
      .map((h) => {
        const isBuy = h.action_type === "buy";
        const cls = isBuy ? "buy" : "sell";
        const shortAct = isBuy ? "吸" : "抛";
        const namePart = isIm ? "" : `${escapeHtml(h.name)} `;
        const clickable = !isIm && h.code ? `data-code="${escapeHtml(h.code)}"` : "";
        const activeMark = !isIm && h.code === state.selectedStock ? " style=\"box-shadow:0 0 0 1px #60a5fa;\"" : "";
        let evalTip = "";
        if (h.eval_status && h.realized_ret_pct != null) {
          const retVal = Number(h.realized_ret_pct);
          const sign = retVal >= 0 ? "+" : "";
          const stMap = { hit: "命中", miss: "止损/反向", flat: "持平" };
          evalTip = ` · 30m实盘 ${sign}${retVal.toFixed(2)}% (${stMap[h.eval_status] || h.eval_status})`;
        }
        return `
          <span class="t0-hist-chip ${cls}" ${clickable}${activeMark} title="${escapeHtml(h.time)} ${escapeHtml(h.name)} ${escapeHtml(h.action)}(${escapeHtml(h.win_rate)}%) · 触发价 ${Number(h.price || 0).toFixed(2)} · ${escapeHtml(h.advice_text || "")}${escapeHtml(evalTip)}">
            <strong>${escapeHtml((h.time || "").slice(0, 5))}</strong> ${namePart}${shortAct}${escapeHtml(h.win_rate)}% <strong>${Number(h.price || 0).toFixed(2)}</strong>
          </span>
        `;
      })
      .join("");

    if (!isIm) {
      el.querySelectorAll(".t0-hist-chip[data-code]").forEach((chip) => {
        chip.addEventListener("click", () => selectStockTarget(chip.dataset.code, false));
      });
    }
  }

  function renderT0Scan(data) {
    const idxLabel = CORE_INDEX_NAMES[state.selectedIndex] || data.im?.name || "核心指数";
    const gbdtReady = Boolean(data.gbdt_status && data.gbdt_status.ready);
    renderT0HeaderBadge("imT0HeaderInfo", data.im, idxLabel, gbdtReady);
    renderT0HeaderBadge("stockT0HeaderInfo", data.focus_stock, "自选股", gbdtReady);

    // Immediate alert whenever win_rate > 90% on index or any watchlist stock
    _pruneAlertCooldown(Date.now());
    (data.alerts || []).forEach((sig) => {
      const alertKey = `t0_${sig.code}_${sig.time}_${sig.action_type}`;
      if (state.alertCooldown[alertKey]) return;
      state.alertCooldown[alertKey] = Date.now();
      const isBuy = sig.action_type === "buy";
      const metricLabel = sig.signal_mode === "gbdt" ? `GBDT概率 ${sig.win_rate}%` : `胜率 ${sig.win_rate}%`;
      showToast(
        `⚡ 5m ${sig.action}（${metricLabel}）· ${sig.name}`,
        sig.advice_text || `现价 ${sig.price}`,
        isBuy ? "bull" : "bear"
      );
      playDoubleAlertBeep(isBuy);
    });

    // Today's persisted >90% signal history (shown on chart markPoints + inline header chips)
    state.todaySignals = data.history || [];
    const imHistory = state.todaySignals.filter((h) => h.code === state.selectedIndex);
    const stockHistory = state.todaySignals.filter((h) => h.code !== state.selectedIndex);
    renderT0InlineHistory("imT0HistoryBar", imHistory, true);
    renderT0InlineHistory("stockT0HistoryBar", stockHistory, false);

    const histSig = state.todaySignals
      .map((h) => h.dedup_key || `${h.code}_${h.time}_${h.action_type}`)
      .join(",");
    const historyChanged = histSig !== state.lastT0HistorySig;
    state.lastT0HistorySig = histSig;

    if (historyChanged && state.lastData) {
      if (state.lastData.index_trend) {
        renderResonanceChart(
          state.charts.indexTrend,
          document.getElementById("indexTrendSubtitle"),
          state.lastData.index_trend,
          state.lastData.flow,
          false
        );
      }
      if (state.lastData.stock_trend) {
        renderResonanceChart(
          state.charts.stockTrend,
          document.getElementById("stockTrendSubtitle"),
          state.lastData.stock_trend,
          state.lastData.stock_flow,
          true,
          state.lastData.stock_microstructure || null
        );
      }
    }
  }

  async function runT0Scan(manual = false) {
    if (state.inFlight.t0 && !manual) return;
    state.inFlight.t0 = true;
    try {
      const wlStr = state.watchlist.join(",");
      const res = await localFetch(
        `/api/t0/scan?index_code=${encodeURIComponent(state.selectedIndex)}&stock_code=${encodeURIComponent(state.selectedStock)}&watchlist=${encodeURIComponent(wlStr)}`
      );
      if (!res.ok) throw new Error("5m高抛低吸扫描失败");
      const data = await res.json();
      renderAiStatus(data.ai_status, data.gbdt_status, data.live_eval);
      renderT0Scan(data);
    } catch (_) {
    } finally {
      state.inFlight.t0 = false;
    }
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function closeNewsModal() {
    document.getElementById("newsModal")?.classList.add("hidden");
  }

  function openNewsModal(nid) {
    const it = state.newsMap[nid];
    const modal = document.getElementById("newsModal");
    if (!it || !modal) return;
    const ai = it.ai || {};
    const sent = ai.sentiment || "neutral";
    const badgeCls = sent.startsWith("bull") ? "badge-bull" : sent.startsWith("bear") ? "badge-bear" : "badge-neutral";
    const sectorsHtml = (ai.sectors || []).map((s) => `<span class="badge badge-info">${escapeHtml(s)}</span>`).join("");

    document.getElementById("newsModalMeta").innerHTML = `
      <span class="muted">${escapeHtml(it.time)}</span>
      <span class="badge ${badgeCls}">${escapeHtml(ai.label || "中性")}</span>
      ${sectorsHtml}
    `;
    document.getElementById("newsModalTitle").textContent = it.title || "";
    const bodyEl = document.getElementById("newsModalBody");
    bodyEl.textContent = it.content && it.content !== it.title ? it.content : "（该快讯无更多正文）";
    document.getElementById("newsModalReason").textContent = `快讯研判：${ai.reason || "-"}`;

    modal.classList.remove("hidden");
  }

  async function fetchNews() {
    if (state.inFlight.news) return;
    state.inFlight.news = true;
    const trackEl = document.getElementById("newsTickerTrack");
    try {
      const res = await localFetch(`/api/news?limit=18&important_only=${state.newsImportantOnly}`);
      if (!res.ok) throw new Error("快讯拉取失败");
      const data = await res.json();
      renderAiStatus(data.ai_status, data.gbdt_status);

      const items = data.items || [];
      items.forEach((it) => {
        if (it.id in state.newsMap) delete state.newsMap[it.id];
        state.newsMap[it.id] = it;
      });
      const mapKeys = Object.keys(state.newsMap);
      if (mapKeys.length > 200) {
        mapKeys.slice(0, mapKeys.length - 200).forEach((k) => delete state.newsMap[k]);
      }

      if (!items.length) {
        state.lastNewsSignature = "";
        if (trackEl) {
          trackEl.innerHTML = `<div class="ticker-item muted" style="width:100%;flex:1;cursor:default;">暂无重要突发快讯，可点击左侧「全部」查看全部快讯</div>`;
        }
        return;
      }

      // Alert on newly arrived strong bull/bear breaking news
      const isInitial = state.seenNewsIds.size === 0;
      items.forEach((it) => {
        if (!isInitial && !state.seenNewsIds.has(it.id) && state.alertsEnabled) {
          const s = it.ai?.sentiment;
          if (s === "bull_strong" || s === "bear_strong") {
            fireAlert(
              `news_${it.id}`,
              `突发${it.ai.label}快讯`,
              it.title,
              s === "bull_strong" ? "bull" : "bear",
              s === "bull_strong"
            );
          }
        }
        state.seenNewsIds.add(it.id);
      });
      if (state.seenNewsIds.size > 400) {
        const keep = Array.from(state.seenNewsIds).slice(-200);
        state.seenNewsIds = new Set(keep);
      }

      const sig =
        `${state.newsImportantOnly}|` +
        items.map((it) => `${it.id}:${it.ai?.sentiment || ""}`).join(",");
      if (sig === state.lastNewsSignature) return;
      state.lastNewsSignature = sig;

      if (!trackEl) return;
      const viewport = document.getElementById("newsTickerViewport");
      const prevScrollLeft = viewport ? viewport.scrollLeft : 0;

      trackEl.innerHTML = items
        .map((it) => {
          const ai = it.ai || {};
          const sent = ai.sentiment || "neutral";
          const badgeCls = sent.startsWith("bull") ? "bull" : sent.startsWith("bear") ? "bear" : "neutral";
          const label = ai.label || "中性";
          const sectors = (ai.sectors || []).length ? ` [${ai.sectors.join("/")}]` : "";
          const fullTip = `${it.time} · ${label}${sectors}\n${it.title}（点击查看全文）`;
          return `
            <div class="ticker-item ${sent}" data-nid="${escapeHtml(it.id)}" title="${escapeHtml(fullTip)}">
              <div class="ticker-row-top">
                <span class="ticker-time">${escapeHtml(it.time)}</span>
                <span class="ticker-badge ${badgeCls}">${escapeHtml(label)}</span>
                <span class="ticker-title">${escapeHtml(it.title)}</span>
              </div>
              <div class="ticker-row-bottom">
                <span class="ticker-reason">${escapeHtml(ai.reason || "-")}</span>
              </div>
            </div>
          `;
        })
        .join("");

      trackEl.querySelectorAll(".ticker-item[data-nid]").forEach((card) => {
        card.addEventListener("click", () => {
          openNewsModal(card.dataset.nid);
        });
      });

      if (viewport) viewport.scrollLeft = prevScrollLeft;
    } catch (_) {
    } finally {
      state.inFlight.news = false;
    }
  }

  function isTradingSessionNow() {
    if (state.lastData && state.lastData.session) {
      return state.lastData.session.code === "trading";
    }
    const now = new Date();
    const day = now.getDay();
    if (day === 0 || day === 6) return false;
    const mins = now.getHours() * 60 + now.getMinutes();
    return (mins >= 9 * 60 + 30 && mins <= 11 * 60 + 30) || (mins >= 13 * 60 && mins <= 15 * 60);
  }

  function jitterMs(baseMs) {
    return Math.round(baseMs * (0.8 + Math.random() * 0.4));
  }

  function isMarketClosedNow() {
    if (state.lastData && state.lastData.session) {
      return state.lastData.session.code === "closed";
    }
    return false;
  }

  function startAiAndNewsTimers() {
    fetchNews();
    runT0Scan(false);

    const scheduleNews = () => {
      setTimeout(() => {
        if (!state.pausedByShell && !document.hidden && !isMarketClosedNow()) {
          fetchNews();
        }
        scheduleNews();
      }, jitterMs(60000));
    };
    scheduleNews();

    const scheduleT0 = () => {
      setTimeout(() => {
        if (!state.pausedByShell && !document.hidden && isTradingSessionNow()) {
          runT0Scan(false);
        }
        scheduleT0();
      }, jitterMs(45000));
    };
    scheduleT0();
  }

  function resetTimer() {
    if (state.timerId) clearTimeout(state.timerId);
    state.timerId = null;
    if (state.pausedByShell || document.hidden) return;
    const ms = state.effectiveRefreshMs;
    if (ms > 0) {
      state.timerId = setTimeout(async () => {
        await refreshAll(false);
        resetTimer();
      }, jitterMs(ms));
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      resetTimer();
    } else if (!state.pausedByShell) {
      refreshAll(false);
      resetTimer();
    }
  });

  function bindEvents() {
    document.querySelectorAll("#modeSegmented button").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const mode = btn.dataset.mode;
        document.querySelectorAll("#modeSegmented button").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        document.getElementById("activeChannelLabel").textContent = "正在切换通道...";
        await localFetch("/api/channels/mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode }),
        });
        await refreshAll(false);
      });
    });

    document.getElementById("probeBtn").addEventListener("click", async () => {
      const btn = document.getElementById("probeBtn");
      btn.textContent = "探测中...";
      btn.disabled = true;
      try {
        const res = await localFetch("/api/channels/probe", { method: "POST" });
        const status = await res.json();
        renderChannels(status);
      } finally {
        btn.textContent = "探测通道";
        btn.disabled = false;
      }
    });

    document.getElementById("refreshNowBtn").addEventListener("click", async () => {
      const btn = document.getElementById("refreshNowBtn");
      btn.textContent = "刷新中...";
      btn.disabled = true;
      try {
        await refreshAll(true);
      } finally {
        btn.textContent = "立即刷新";
        btn.disabled = false;
      }
    });

    document.querySelectorAll("#newsFilterTabs button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.newsImportantOnly = btn.dataset.important === "true";
        state.lastNewsSignature = "";
        document.querySelectorAll("#newsFilterTabs button").forEach((b) => b.classList.toggle("active", b === btn));
        const vp = document.getElementById("newsTickerViewport");
        if (vp) vp.scrollLeft = 0;
        fetchNews();
      });
    });

    const tickerVp = document.getElementById("newsTickerViewport");
    if (tickerVp) {
      tickerVp.addEventListener(
        "wheel",
        (e) => {
          if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
            e.preventDefault();
            tickerVp.scrollLeft += e.deltaY;
          }
        },
        { passive: false }
      );
      const prevBtn = document.getElementById("newsPrevBtn");
      const nextBtn = document.getElementById("newsNextBtn");
      if (prevBtn) {
        prevBtn.addEventListener("click", () => {
          tickerVp.scrollBy({ left: -tickerVp.clientWidth, behavior: "smooth" });
        });
      }
      if (nextBtn) {
        nextBtn.addEventListener("click", () => {
          tickerVp.scrollBy({ left: tickerVp.clientWidth, behavior: "smooth" });
        });
      }
    }

    document.getElementById("alertToggleBtn").addEventListener("click", (e) => {
      state.alertsEnabled = !state.alertsEnabled;
      const btn = e.currentTarget;
      btn.textContent = state.alertsEnabled ? "预警：开" : "预警：关";
      btn.classList.toggle("btn-active-warn", state.alertsEnabled);
      if (state.alertsEnabled) {
        playBeep(true);
        showToast("盘中异动预警已开启", "多空情绪极端值或近15分钟宽基ETF净申购±5亿将自动弹窗+提示音", "warn");
      }
    });

    document.getElementById("exportBtn").addEventListener("click", exportReviewMarkdown);

    document.getElementById("refreshInterval").addEventListener("change", (e) => {
      state.refreshMs = Number(e.target.value);
      state.effectiveRefreshMs = state.refreshMs;
      resetTimer();
    });

    document.getElementById("indexTrendSelect")?.addEventListener("change", (e) => {
      selectIndexTarget(e.target.value);
    });

    document.getElementById("newsModalClose")?.addEventListener("click", closeNewsModal);
    document.getElementById("newsModalBackdrop")?.addEventListener("click", closeNewsModal);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeNewsModal();
    });

    document.getElementById("stockTrendSelect").addEventListener("change", (e) => {
      selectStockTarget(e.target.value, false);
    });

    document.getElementById("microToggleBtn")?.addEventListener("click", (e) => {
      state.showMicroOverlay = !state.showMicroOverlay;
      const btn = e.currentTarget;
      btn.textContent = state.showMicroOverlay ? "逐笔透视：开" : "逐笔透视：关";
      btn.classList.toggle("active", state.showMicroOverlay);
      if (state.lastData && state.lastData.stock_trend) {
        renderResonanceChart(
          state.charts.stockTrend,
          document.getElementById("stockTrendSubtitle"),
          state.lastData.stock_trend,
          state.lastData.stock_flow,
          true,
          state.lastData.stock_microstructure || null
        );
      }
    });

    document.getElementById("quickStockForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = document.getElementById("quickStockInput");
      const raw = input.value.trim().replace(/^(sh|sz|bj)/i, "");
      if (!/^\d{6}$/.test(raw)) {
        alert("请输入正确的 6 位 A 股或 ETF 代码");
        return;
      }
      input.value = "";
      selectStockTarget(raw, false);
    });

    const wlInput = document.getElementById("stockCodeInput");
    const wlSuggest = document.getElementById("watchlistSuggest");

    function addStockCode(code, name = "") {
      if (!/^\d{6}$/.test(code)) return false;
      if (name) state.watchlistMap[code] = name;
      if (!state.watchlist.includes(code)) {
        state.watchlist.unshift(code);
        saveWatchlist();
        syncWatchlistToReview("add", code, name);
      }
      wlInput.value = "";
      wlSuggest.classList.add("hidden");
      wlSuggest.innerHTML = "";
      fetchWatchlist(true);
      selectStockTarget(code, false);
      return true;
    }

    wlInput.addEventListener("input", () => {
      const q = wlInput.value.trim();
      if (state.searchTimer) clearTimeout(state.searchTimer);
      if (!q) {
        wlSuggest.classList.add("hidden");
        wlSuggest.innerHTML = "";
        return;
      }
      state.searchTimer = setTimeout(async () => {
        try {
          const res = await localFetch(`/api/search?q=${encodeURIComponent(q)}`);
          const data = await res.json();
          const items = data.items || [];
          if (!items.length) {
            wlSuggest.classList.add("hidden");
            return;
          }
          wlSuggest.innerHTML = items
            .map(
              (it) => `
            <div class="suggest-item" data-code="${escapeHtml(it.code)}" data-name="${escapeHtml(it.name)}">
              <span><strong>${escapeHtml(it.name)}</strong> <span class="muted">${escapeHtml(it.code)}</span></span>
              <span class="badge badge-neutral">${escapeHtml(it.kind)}</span>
            </div>
          `
            )
            .join("");
          wlSuggest.classList.remove("hidden");
          wlSuggest.querySelectorAll(".suggest-item").forEach((el) => {
            el.addEventListener("click", () => addStockCode(el.dataset.code, el.dataset.name));
          });
        } catch (_) {}
      }, 220);
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest("#watchlistForm")) {
        wlSuggest.classList.add("hidden");
      }
    });

    document.getElementById("watchlistForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const raw = wlInput.value.trim().replace(/^(sh|sz|bj)/i, "");
      if (addStockCode(raw)) return;
      // Fallback: if user typed Chinese/pinyin and pressed Enter directly, pick first search match
      if (raw) {
        try {
          const res = await localFetch(`/api/search?q=${encodeURIComponent(raw)}`);
          const data = await res.json();
          if (data.items && data.items.length) {
            addStockCode(data.items[0].code, data.items[0].name);
            return;
          }
        } catch (_) {}
      }
      alert("未找到匹配股票，请输入 6 位代码或股票简称（如 茅台 / 600519）");
    });
  }

  window.addEventListener("message", (e) => {
    const trustedOrigins = new Set([window.location.origin]);
    if (REVIEW_API) trustedOrigins.add(REVIEW_API);
    if (!trustedOrigins.has(e.origin)) return;
    const msg = e.data || {};
    if (msg.type === "set-review-token" && typeof msg.token === "string" && msg.token) {
      if (REVIEW_API && e.origin === REVIEW_API) {
        REVIEW_TOKEN = msg.token;
      }
      return;
    }
    if (msg.type === "set-theme" && (msg.theme === "dark" || msg.theme === "light")) {
      document.documentElement.setAttribute("data-theme", msg.theme);
      return;
    }
    if (msg.type === "focus-stock" && /^\d{6}$/.test(String(msg.code || ""))) {
      if (msg.name) state.watchlistMap[msg.code] = msg.name;
      selectStockTarget(String(msg.code), true);
    } else if (msg.type === "sync-watchlist" && Array.isArray(msg.items)) {
      const valid = msg.items.filter((it) => /^\d{6}$/.test(String(it.symbol || "")));
      if (valid.length) {
        state.watchlist = valid.map((it) => String(it.symbol));
        valid.forEach((it) => {
          if (it.name) state.watchlistMap[it.symbol] = it.name;
        });
        saveWatchlist();
        renderStockSelector();
        fetchWatchlist(true);
      }
    } else if (msg.type === "visibility") {
      if (msg.active === false) {
        state.pausedByShell = true;
        resetTimer();
      } else if (msg.active === true) {
        state.pausedByShell = false;
        resetTimer();
        refreshAll(false);
        Object.values(state.charts).forEach((c) => c && c.resize());
      }
    }
  });

  initCharts();
  renderStockSelector();
  bindEvents();
  if (REVIEW_API) syncWatchlistFromReview();
  refreshAll();
  resetTimer();
  startAiAndNewsTimers();
})();
