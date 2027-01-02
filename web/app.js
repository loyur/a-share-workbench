(() => {
  const LOCAL_TOKEN = document.querySelector('meta[name="ashare-token"]')?.getAttribute("content") || "";
  const state = {
    theme: localStorage.getItem("ashare_theme") || "dark",
    datesInfo: null,
    currentDate: null,
    currentReport: null,
    sentMode: "effect", // effect | counts
    wlDraft: [],
    noteDirty: false,
    aiStatus: null,
    wlAiBusy: false,
    fullAiBusy: false,
    autoSync: null,
    wasAutoRunning: false,
    lastAutoCompletedCount: 0,
    autoSyncPollTimer: null,
    activeEventSource: null,
    reportAbort: null,
    reportReqSeq: 0,
    weeklyMarkdown: "",
    weeklyRange: "",
    weeklyReqSeq: 0,
    charts: { turnover: null, sentiment: null, heatmap: null },
  };

  const $ = (id) => document.getElementById(id);

  function esc(v) {
    if (v === null || v === undefined) return "-";
    return String(v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtNum(v, d = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
    return Number(v).toLocaleString("zh-CN", { minimumFractionDigits: d, maximumFractionDigits: d });
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
    const n = Number(v);
    return (n > 0 ? "+" : "") + n.toFixed(2) + "%";
  }

  function pctCls(v) {
    if (v === null || v === undefined) return "";
    const n = Number(v);
    return n > 0 ? "up-text" : n < 0 ? "down-text" : "";
  }

  function toast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  async function api(url, opts = {}) {
    const { timeoutMs, ...fetchOpts } = opts;
    const headers = new Headers(fetchOpts.headers || {});
    if (LOCAL_TOKEN) headers.set("X-Local-Token", LOCAL_TOKEN);
    const isLongAi =
      url.includes("/api/ai/review") ||
      url.includes("/api/watchlist/ai-review") ||
      (url.includes("/api/review/weekly") && url.includes("use_llm=true"));
    const effectiveTimeout = timeoutMs !== undefined ? timeoutMs : (isLongAi ? 0 : 30000);
    let signal = fetchOpts.signal;
    if (effectiveTimeout > 0 && typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
      const timeoutSig = AbortSignal.timeout(effectiveTimeout);
      signal = signal && typeof AbortSignal.any === "function" ? AbortSignal.any([signal, timeoutSig]) : (signal || timeoutSig);
    }
    const res = await fetch(url, { ...fetchOpts, headers, signal });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        detail = j.detail || j.error || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function applyTheme(t) {
    state.theme = t;
    localStorage.setItem("ashare_theme", t);
    document.documentElement.setAttribute("data-theme", t);
    $("btnTheme").textContent = t === "dark" ? "☀" : "🌙";
    if (state.currentReport?.data) {
      renderCharts(state.currentReport.data);
    }
  }

  function svgSparkline(values, isUp) {
    if (!values || values.length < 2) return "";
    const w = 112, h = 30, px = 3, py = 3;
    const mn = Math.min(...values), mx = Math.max(...values);
    const span = mx !== mn ? mx - mn : 1;
    const pts = values.map((v, i) => {
      const x = px + ((w - px * 2) * i) / (values.length - 1);
      const y = py + (h - py * 2) - ((v - mn) / span) * (h - py * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const stroke = isUp ? "#ef4444" : "#22c55e";
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><polyline fill="none" stroke="${stroke}" stroke-width="1.8" points="${pts.join(" ")}" /></svg>`;
  }

  function renderIntegrity(info) {
    const box = $("integrityBox");
    const miss = info.missing_dates || [];
    const dataOnly = info.data_only_dates || [];
    const totalPending = new Set([...miss, ...dataOnly]).size;

    const topTaskBtn = $("btnOpenTasks");
    if (topTaskBtn) {
      topTaskBtn.textContent = totalPending > 0 ? `⚡ 补齐 / 拉数 (${totalPending})` : "⚡ 补齐 / 拉数";
    }
    if ($("syncMissingSummary")) {
      $("syncMissingSummary").textContent = totalPending > 0
        ? `检测到 ${miss.length} 天缺行情/报告、${dataOnly.length} 天待补 AI 复盘，点击右侧按钮一键按序全部补齐。`
        : "最近 20 个交易日的数据、AI 复盘与报告已完整（也可点右侧按钮检查今日盘后）。";
    }

    if (!miss.length && !dataOnly.length) {
      box.classList.add("hidden");
      return;
    }
    const parts = [];
    if (miss.length) parts.push(`<div>缺数据/报告：<b>${miss.slice(0, 4).map(esc).join(", ")}</b>${miss.length > 4 ? " 等" : ""}</div>`);
    if (dataOnly.length) parts.push(`<div>待补 AI 复盘：<b>${dataOnly.slice(0, 4).map(esc).join(", ")}</b>${dataOnly.length > 4 ? " 等" : ""}</div>`);
    box.innerHTML = `<strong>完整性检查提醒</strong>${parts.join("")}<div class="integrity-actions"><button id="btnIntegritySyncAll" class="btn btn-primary btn-sm">⚡ 一键补齐全部 (${totalPending}天)</button><button id="btnIntegrityFix" class="mini-btn">单日补跑</button></div>`;
    box.classList.remove("hidden");
    $("btnIntegritySyncAll").onclick = () => startSyncMissing();
    $("btnIntegrityFix").onclick = () => openTasksModal(miss[0] || dataOnly[0]);
  }

  function renderDateList(info) {
    const listEl = $("dateList");
    const items = info.items || [];
    if (!items.length) {
      listEl.innerHTML = `<div class="muted-xs" style="padding:12px;">暂无历史数据</div>`;
      return;
    }
    const grouped = {};
    for (const it of items) {
      const ym = it.date.slice(0, 7);
      (grouped[ym] = grouped[ym] || []).push(it);
    }
    const html = [];
    for (const [ym, arr] of Object.entries(grouped)) {
      html.push(`<div class="month-label">${esc(ym)}（${arr.length}日）</div>`);
      for (const it of arr) {
        const active = it.date === state.currentDate ? "active" : "";
        const amt = it.total_amount_yi ? `${(it.total_amount_yi / 10000).toFixed(2)}万亿` : "-";
        const med = it.median_pct_chg !== null && it.median_pct_chg !== undefined ? fmtPct(it.median_pct_chg) : "-";
        const badges = [];
        if (it.alert_count > 0) badges.push(`<span class="badge badge-up">预警${it.alert_count}</span>`);
        if (it.has_note) badges.push(`<span class="badge badge-blue">记</span>`);
        html.push(`
          <div class="date-item ${active}" data-date="${esc(it.date)}">
            <div class="date-item-top">
              <span><span class="status-dot dot-${esc(it.status)}"></span>${esc(it.date)}</span>
              <span>${badges.join(" ")}</span>
            </div>
            <div class="date-item-meta"><span>量 ${amt}</span><span class="${pctCls(it.median_pct_chg)}">中位 ${med}</span></div>
            <div class="date-item-hl">${esc(it.headline || (it.has_data ? "纯数据看板" : "未拉取"))}</div>
          </div>
        `);
      }
    }
    listEl.innerHTML = html.join("");
    listEl.querySelectorAll(".date-item").forEach((el) => {
      el.onclick = () => loadReport(el.dataset.date).catch((e) => {
        console.error(e);
        toast("加载复盘失败：" + e.message);
      });
    });
  }

  function highlightActiveDate(dateIso) {
    const listEl = $("dateList");
    if (!listEl) return false;
    const items = listEl.querySelectorAll(".date-item");
    if (!items.length) return false;
    let found = false;
    items.forEach((el) => {
      const isMatch = el.dataset.date === dateIso;
      el.classList.toggle("active", isMatch);
      if (isMatch) found = true;
    });
    return found;
  }

  async function loadDates(autoSelect = false) {
    const info = await api("/api/dates");
    state.datesInfo = info;
    renderIntegrity(info);
    if (autoSelect) {
      const firstAvail = (info.items || []).find((x) => x.has_data) || (info.items || [])[0];
      const target = firstAvail ? firstAvail.date : info.today_iso;
      await loadReport(target);
    } else {
      renderDateList(info);
    }
  }

  async function loadReport(dateIso) {
    if (state.noteDirty && state.currentDate && dateIso !== state.currentDate) {
      if (!window.confirm(`当前 ${state.currentDate} 的复盘日记有未保存修改，确定放弃并切换到 ${dateIso} 吗？`)) {
        return;
      }
    }
    const preserveDirtyNote = Boolean(state.noteDirty && state.currentDate && dateIso === state.currentDate);
    if (state.reportAbort) state.reportAbort.abort();
    const ctrl = new AbortController();
    state.reportAbort = ctrl;
    const reqSeq = ++state.reportReqSeq;

    state.currentDate = dateIso;
    $("currentDateBadge").textContent = dateIso;
    if (state.datesInfo && !highlightActiveDate(dateIso)) {
      renderDateList(state.datesInfo);
    }

    let rep;
    try {
      rep = await api(`/api/report/${dateIso}`, { signal: ctrl.signal });
    } catch (err) {
      if (err?.name === "AbortError") return;
      throw err;
    }
    if (reqSeq !== state.reportReqSeq) return;
    state.currentReport = rep;

    $("noteDateLabel").textContent = dateIso;
    if (!preserveDirtyNote) {
      $("noteEditor").value = rep.note || "";
      state.noteDirty = false;
      $("noteStatus").textContent = "已同步";
    }

    if (!rep.has_data || rep.data?.is_trading_day === false) {
      $("dashboard").classList.add("hidden");
      $("emptyState").classList.remove("hidden");
      $("emptyState").querySelector("h2").textContent = rep.data?.is_trading_day === false ? `${dateIso} 为非交易日/休市` : `${dateIso} 暂无行情数据`;
      return;
    }

    $("emptyState").classList.add("hidden");
    $("dashboard").classList.remove("hidden");
    try {
      renderDashboard(rep);
    } catch (err) {
      console.error(err);
      toast("页面渲染异常：" + err.message);
    }
  }

  function renderDashboard(rep) {
    const data = rep.data;
    const ana = rep.analysis || {};
    const hasAna = rep.has_analysis;
    const mb = data.market_breadth || {};
    const sent = data.sentiment || {};
    const dq = data.data_quality || {};

    // Banners
    const banners = [];
    if (!hasAna) {
      banners.push(`<div class="banner banner-info"><span><strong>纯行情数据模式：</strong>当前日期尚未生成完整 AI 复盘（<code>${esc(rep.date_iso)}_analysis.json</code>）。</span><div style="display:flex;gap:8px;flex-wrap:wrap;"><button class="btn btn-sm btn-primary" id="btnBannerRunFullAi">✨ 一键 AI 复盘（云端 LLM）</button><button class="btn btn-sm btn-ghost" id="btnBannerCopyPrompt">复制提示词</button></div></div>`);
    }
    if ((dq.warnings || []).length) {
      banners.push(`<div class="banner banner-warn"><span><strong>数据质量提示：</strong>${dq.warnings.map(esc).join("；")}</span></div>`);
    }
    const wlAlerts = (data.watchlist || []).filter((w) => w.matched && ["take_profit_hit", "stop_loss_hit", "near_take_profit", "near_stop_loss"].includes(w.alert_status));
    if (wlAlerts.length) {
      banners.push(`<div class="banner banner-alert"><span><strong>自选股预警触发：</strong>${wlAlerts.map((w) => `${esc(w.name)}（${esc(w.alert_message)}）`).join("；")}</span></div>`);
    }
    $("bannerZone").innerHTML = banners.join("");
    const bRunFull = $("btnBannerRunFullAi");
    if (bRunFull) bRunFull.onclick = () => runFullAiReview(bRunFull);
    const bCopy = $("btnBannerCopyPrompt");
    if (bCopy) bCopy.onclick = () => copyPrompt();

    // Hero
    $("heroDateCn").textContent = ana.ai_engine ? `${rep.date_iso} · ${ana.ai_engine}` : rep.date_iso;
    $("heroHeadline").textContent = ana.market_headline || `纯行情数据看板 · 全A涨跌幅中位数 ${fmtPct(mb.median_pct_chg)}`;
    $("heroStats").innerHTML = `
      <div class="hero-stat"><div class="hero-stat-label">全市场总成交额</div><div class="hero-stat-value">${fmtNum(mb.total_amount_yi)} 亿</div><div class="hero-stat-sub">较前日 ${fmtNum(mb.amount_diff_yi)} 亿</div></div>
      <div class="hero-stat"><div class="hero-stat-label">涨跌家数 / 涨跌中位数</div><div class="hero-stat-value"><span style="color:#fca5a5">${mb.up_count ?? 0}</span> / <span style="color:#86efac">${mb.down_count ?? 0}</span> <span style="font-size:14px;">(${fmtPct(mb.median_pct_chg)})</span></div><div class="hero-stat-sub">平盘 ${mb.flat_count ?? 0} · 共 ${mb.total_stocks ?? 0} 只</div></div>
      <div class="hero-stat"><div class="hero-stat-label">情绪定调</div><div class="hero-stat-value">${esc(ana.sentiment_phase || "纯数据模式")}</div><div class="hero-stat-sub">封板率 ${fmtNum(sent.seal_rate_pct, 1)}% · 最高 ${sent.max_board_height ?? 0} 板</div></div>
      <div class="hero-stat"><div class="hero-stat-label">昨日涨停今日溢价</div><div class="hero-stat-value" style="color:${(sent.prev_lu_avg_premium_pct || 0) >= 0 ? "#fca5a5" : "#86efac"}">${fmtPct(sent.prev_lu_avg_premium_pct)}</div><div class="hero-stat-sub">连板晋级率 ${fmtNum(sent.promotion_rate_pct, 1)}%（${sent.promotion_count ?? 0}/${sent.prev_limit_up_count ?? 0}）</div></div>
    `;

    // Indices
    const fcMap = Object.fromEntries((ana.index_forecasts || []).map((x) => [x.name, x]));
    $("indicesCards").innerHTML = (data.indices || []).map((idx) => {
      const pct = idx.pct_chg;
      const cls = pct > 0 ? "up" : pct < 0 ? "down" : "";
      return `
        <div class="index-card ${cls}">
          <div class="index-head-row">
            <div>
              <div class="index-name">${esc(idx.name)}</div>
              <div class="index-point">${fmtNum(idx.close)}</div>
              <div class="index-change ${pctCls(pct)}">${fmtPct(pct)}</div>
            </div>
            <div>${svgSparkline(idx.close_20d || [], (pct || 0) >= 0)}</div>
          </div>
          <div class="index-sub">MA5 ${fmtNum(idx.ma5, 1)} · MA20 ${fmtNum(idx.ma20, 1)}<br>5日 ${fmtPct(idx.pct_5d)} · 本月 ${fmtPct(idx.mtd_pct)}</div>
        </div>
      `;
    }).join("");

    $("indicesTableBody").innerHTML = (data.indices || []).map((idx) => {
      const fc = fcMap[idx.name] || {};
      const st = fc.stance || (hasAna ? "震荡整理" : "待AI点评");
      const maStatus = idx.above_ma5 && idx.above_ma20 ? "站稳 MA5/MA20" : idx.above_ma20 ? "守住 MA20" : "均线下方";
      return `
        <tr>
          <td><strong>${esc(idx.name)}</strong><div class="muted-xs">${esc(idx.ts_code)}</div></td>
          <td>${fmtNum(idx.amount_yi)} 亿<div class="muted-xs ${pctCls(idx.amount_chg_pct)}">量变 ${fmtPct(idx.amount_chg_pct)}</div></td>
          <td>${maStatus}<div class="muted-xs">MA10 ${fmtNum(idx.ma10, 1)}</div></td>
          <td><span class="badge badge-blue">${esc(st)}</span> ${esc(fc.comment || (hasAna ? "" : "待补充 AI 预判"))}</td>
        </tr>
      `;
    }).join("");

    // News
    const news = ana.major_news || [];
    $("newsContainer").innerHTML = news.length
      ? `<div class="news-grid">${news.map((n) => {
          const imp = n.impact || "中性";
          const bCls = imp.includes("利好") ? "badge-up" : (imp.includes("利空") || imp.includes("警惕") ? "badge-down" : "badge-gold");
          return `<div class="news-card"><div style="display:flex;justify-content:space-between;"><span class="badge badge-blue">${esc(n.category || "要闻")}</span><span class="badge ${bCls}">${esc(imp)}</span></div><strong>${esc(n.title)}</strong><div class="muted-xs" style="color:var(--text);font-size:13px;">${esc(n.summary)}</div><div class="news-impact"><strong>市场影响：</strong>${esc(n.market_impact)}</div></div>`;
        }).join("")}</div>`
      : `<div class="callout">暂无重磅财经要闻录入（纯行情数据模式）。</div>`;

    // Sentiment & Moneyflow
    $("sentimentGrid").innerHTML = `
      <div class="sent-card"><div class="sent-label">精准涨停</div><div class="sent-val up-text">${sent.limit_up_count ?? 0}</div></div>
      <div class="sent-card"><div class="sent-label">精准跌停</div><div class="sent-val down-text">${sent.limit_down_count ?? 0}</div></div>
      <div class="sent-card"><div class="sent-label">炸板家数</div><div class="sent-val">${sent.broken_limit_count ?? 0}</div></div>
      <div class="sent-card"><div class="sent-label">封板率</div><div class="sent-val">${fmtNum(sent.seal_rate_pct, 1)}%</div></div>
      <div class="sent-card"><div class="sent-label">昨日涨停溢价</div><div class="sent-val ${pctCls(sent.prev_lu_avg_premium_pct)}">${fmtPct(sent.prev_lu_avg_premium_pct)}</div></div>
      <div class="sent-card"><div class="sent-label">连板晋级率</div><div class="sent-val">${fmtNum(sent.promotion_rate_pct, 1)}%</div></div>
    `;
    const hbs = sent.high_board_stocks || [];
    $("highBoardWrap").innerHTML = hbs.length
      ? hbs.slice(0, 8).map((h) => `<span class="hb-pill"><strong>${esc(h.name)}</strong> (${esc(h.tag)}) · ${esc((h.lu_desc || "").slice(0, 24))}</span>`).join("")
      : `<span class="muted-xs">今日无高连板梯队</span>`;

    $("mfTopBody").innerHTML = (data.moneyflow_top5 || []).map((x) => `<tr><td><strong>${esc(x.name)}</strong></td><td class="${pctCls(x.pct_change)}">${fmtPct(x.pct_change)}</td><td class="up-text">+${fmtNum(x.net_amount_yi)} 亿</td><td>${fmtPct(x.net_amount_rate)}</td></tr>`).join("");
    $("mfBotBody").innerHTML = (data.moneyflow_bottom5 || []).map((x) => `<tr><td><strong>${esc(x.name)}</strong></td><td class="${pctCls(x.pct_change)}">${fmtPct(x.pct_change)}</td><td class="down-text">${fmtNum(x.net_amount_yi)} 亿</td><td>${fmtPct(x.net_amount_rate)}</td></tr>`).join("");

    // Section 4
    $("monthDaysTag").textContent = `已过滤成分股 < 10 只 · 本月 ${data.month_trading_days ?? 0} 日`;
    $("indTopStrip").innerHTML = `<span class="muted-xs"><strong>行业领涨前 5：</strong></span>` + (data.industries_top5 || []).map((x) => `<span class="mini-tag up-tag">${esc(x.name)} ${fmtPct(x.pct_change)}</span>`).join("");
    $("indBotStrip").innerHTML = `<span class="muted-xs"><strong>行业领跌前 5：</strong></span>` + (data.industries_bottom5 || []).map((x) => `<span class="mini-tag down-tag">${esc(x.name)} ${fmtPct(x.pct_change)}</span>`).join("");
    $("conceptsTopList").innerHTML = (data.concepts_top10 || []).map((c, i) => `<li class="rank-item"><div class="rank-left"><span class="rank-num rank-up">${i + 1}</span><div><strong>${esc(c.name)}</strong><div class="muted-xs">领涨：${esc(c.leading)} (${fmtPct(c.leading_pct)}) · ${c.up_num ?? 0}涨/${c.down_num ?? 0}跌</div></div></div><strong class="up-text">${fmtPct(c.pct_change)}</strong></li>`).join("");
    $("conceptsBotList").innerHTML = (data.concepts_bottom5 || []).map((c, i) => `<li class="rank-item"><div class="rank-left"><span class="rank-num rank-down">${i + 1}</span><div><strong>${esc(c.name)}</strong><div class="muted-xs">${c.up_num ?? 0}涨/${c.down_num ?? 0}跌 · 换手 ${fmtNum(c.turnover_rate)}%</div></div></div><strong class="down-text">${fmtPct(c.pct_change)}</strong></li>`).join("");
    $("mtdStrip").innerHTML = (data.concepts_mtd_top15 || []).slice(0, 10).map((c) => `<span class="mtd-pill">${esc(c.name)} ${fmtPct(c.mtd_pct)}（${c.top20_hits}次前20）</span>`).join("");

    const themes = ana.monthly_top3_themes || [];
    $("themesContainer").innerHTML = themes.length
      ? `<div class="theme-grid">${themes.slice(0, 3).map((t, i) => `<div class="theme-card rank-${i + 1}"><div style="display:flex;justify-content:space-between;align-items:center;"><strong>NO.${i + 1} ${esc(t.name)}</strong><span class="badge badge-blue">${esc(t.tag)}</span></div><div style="font-size:13px;"><strong>核心逻辑：</strong>${esc(t.logic)}</div><div style="font-size:13px;"><strong>参与节奏：</strong>${esc(t.strategy)}</div></div>`).join("")}</div>`
      : `<div class="callout">待补充 AI 主线提炼。</div>`;

    // Section 5 & 6 helpers: 技术分析与预期走势概率
    const normalizeProb = (tp) => {
      if (!tp || typeof tp !== "object") return null;
      const u = Number(tp.up ?? tp.rise ?? tp.bull);
      const f = Number(tp.sideways ?? tp.flat ?? tp.oscillate ?? tp.neutral);
      const d = Number(tp.down ?? tp.fall ?? tp.bear);
      if ([u, f, d].some((x) => Number.isNaN(x))) return null;
      const sum = u + f + d;
      if (sum <= 0) return null;
      const up = Math.max(0, Math.round((u / sum) * 100));
      const down = Math.max(0, Math.round((d / sum) * 100));
      const sideways = Math.max(0, 100 - up - down);
      return { up, sideways, down };
    };
    const renderProbBadge = (tp) => {
      const p = normalizeProb(tp);
      if (!p) return "";
      if (p.up >= p.sideways && p.up >= p.down) return `<span class="badge badge-up">看涨 ${p.up}%</span>`;
      if (p.sideways >= p.up && p.sideways >= p.down) return `<span class="badge badge-blue">震荡 ${p.sideways}%</span>`;
      return `<span class="badge badge-down">看跌 ${p.down}%</span>`;
    };
    const renderTrendProbBox = (tp, note) => {
      const p = normalizeProb(tp);
      if (!p) {
        return `<div class="trend-prob-box"><div class="prob-head"><span class="prob-title">预期走势概率（3-5日）</span><span class="muted-xs">待刷新 AI 技术分析</span></div></div>`;
      }
      return `
        <div class="trend-prob-box">
          <div class="prob-head">
            <span class="prob-title">预期走势概率（3-5日）</span>
            <span class="prob-labels">
              <span class="prob-up-txt">上涨 ${p.up}%</span>
              <span class="prob-flat-txt">震荡 ${p.sideways}%</span>
              <span class="prob-down-txt">下跌 ${p.down}%</span>
            </span>
          </div>
          <div class="prob-bar" aria-label="预期走势概率条">
            <div class="prob-seg-up" style="width:${p.up}%"></div>
            <div class="prob-seg-flat" style="width:${p.sideways}%"></div>
            <div class="prob-seg-down" style="width:${p.down}%"></div>
          </div>
          ${note ? `<div class="prob-note">${esc(note)}</div>` : ""}
        </div>
      `;
    };
    const resolveTechText = (item, fallbackMsg = "待补充技术分析") => {
      if (item?.technical_analysis) return item.technical_analysis;
      const legacy = [item?.technical_view, item?.capital_view, item?.comment].filter(Boolean).join(" ");
      return legacy || fallbackMsg;
    };

    // Section 5: Potential Stocks
    const pots = ana.potential_stocks || [];
    if (pots.length) {
      $("potentialContainer").innerHTML = `<div class="stock-grid">${pots.map((s) => `
        <div class="stock-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <div><strong>${esc(s.name)}</strong> <span class="muted-xs">${esc(s.symbol)}</span></div>
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
              <button class="mini-btn btn-jump-intraday" data-code="${esc(s.symbol)}" data-name="${esc(s.name)}" title="切到盘中看分时">📈 看分时</button>
              ${renderProbBadge(s.trend_prob)}
              <span class="badge ${(s.tier || "").includes("情绪") ? "badge-up" : "badge-blue"}">${esc(s.tier)}</span>
            </div>
          </div>
          <div class="stock-metrics">
            <span>收盘 <b>${fmtNum(s.close)}</b></span>
            <span class="${pctCls(s.pct_chg)}">涨幅 <b>${fmtPct(s.pct_chg)}</b></span>
            <span>成交 <b>${fmtNum(s.amount_yi)}亿</b></span>
            <span>市值 <b>${fmtNum(s.total_mv_yi, 1)}亿</b></span>
            <span>PE <b>${esc(s.pe_ttm ?? "-")}</b></span>
          </div>
          <div style="font-size:13px;"><strong>入选逻辑：</strong>${esc(s.logic)}</div>
          <div class="stock-tech"><strong>技术分析：</strong>${esc(resolveTechText(s, "待刷新技术面拆解"))}</div>
          ${renderTrendProbBox(s.trend_prob, s.trend_note)}
        </div>
      `).join("")}</div>`;
    } else {
      const emo = (data.emotion_candidates || []).slice(0, 4).map((x) => `${esc(x.name)}(${esc(x.tag)}, ${fmtNum(x.amount_yi)}亿)`).join("、") || "-";
      const trd = (data.trend_candidates || []).slice(0, 4).map((x) => `${esc(x.name)}(${fmtPct(x.pct_chg)}, ${fmtNum(x.amount_yi)}亿)`).join("、") || "-";
      $("potentialContainer").innerHTML = `<div class="callout">暂无 AI 精选分层点评。<br><strong>客观情绪高标池：</strong>${emo}<br><strong>客观趋势中军池：</strong>${trd}</div>`;
    }

    // Section 6: Watchlist
    const wcMap = Object.fromEntries((ana.watchlist_comments || []).map((x) => [x.symbol, x]));
    const wl = data.watchlist || [];
    const fmtFlow = (wan) => {
      if (wan === null || wan === undefined || Number.isNaN(Number(wan))) return null;
      const n = Number(wan);
      const cls = n >= 0 ? "up-text" : "down-text";
      const txt = Math.abs(n) >= 10000 ? `${(n / 10000).toFixed(2)}亿` : `${n.toFixed(1)}万`;
      return `<b class="${cls}">${n >= 0 ? "+" : "-"}${txt.replace("-", "")}</b>`;
    };
    const pBar = $("portfolioSummaryBar");
    const ps = rep.portfolio_summary || null;
    if (pBar) {
      if (ps && ps.stock_count > 0) {
        const items = [
          `<span class="p-stat">标的数 <strong>${ps.stock_count}</strong></span>`,
          ps.has_positions ? `<span class="p-stat">总仓位 <strong>${fmtNum(ps.total_position_pct, 1)}%</strong></span>` : "",
          ps.weighted_day_pct != null ? `<span class="p-stat">组合当日 <strong class="${pctCls(ps.weighted_day_pct)}">${fmtPct(ps.weighted_day_pct)}</strong></span>` : "",
          ps.weighted_pnl_pct != null ? `<span class="p-stat">累计绝对盈亏 <strong class="${pctCls(ps.weighted_pnl_pct)}">${fmtPct(ps.weighted_pnl_pct)}</strong></span>` : "",
          (ps.profit_count || ps.loss_count) ? `<span class="p-stat">盈/亏 <strong>${ps.profit_count} / ${ps.loss_count}</strong></span>` : "",
          (ps.alert_tp_count || ps.alert_sl_count) ? `<span class="p-stat">预警 <strong>止盈${ps.alert_tp_count} / 止损${ps.alert_sl_count}</strong></span>` : "",
          ps.risk_count > 0 ? `<span class="p-stat p-warn">排雷提示 ${ps.risk_count} 只</span>` : "",
          ps.concentration_warning ? `<span class="p-stat p-warn">${esc(ps.concentration_warning)}</span>` : "",
        ].filter(Boolean).join("");
        pBar.innerHTML = items;
        pBar.classList.remove("hidden");
      } else {
        pBar.classList.add("hidden");
      }
    }

    $("watchlistContainer").innerHTML = wl.length
      ? `<div class="stock-grid">${wl.map((w) => {
          if (!w.matched) return `<div class="callout">未匹配：${esc(w.input)}</div>`;
          const wc = wcMap[w.symbol] || {};
          const pnl = w.cost_price != null ? `<span>成本 <b>${fmtNum(w.cost_price)}</b>${w.position ? " · " + esc(w.position) : ""} · 浮盈 <b class="${pctCls(w.pnl_pct)}">${fmtPct(w.pnl_pct)}</b></span>` : "";
          const tpSl = (w.take_profit_price != null || w.stop_loss_price != null)
            ? `<span>${w.take_profit_price != null ? "止盈 " + fmtNum(w.take_profit_price) : ""} ${w.stop_loss_price != null ? "止损 " + fmtNum(w.stop_loss_price) : ""}</span>`
            : "";
          const mf1dHtml = fmtFlow(w.main_net_flow_wan);
          const mf5dHtml = fmtFlow(w.main_net_flow_5d_wan);
          const extraMetrics = [
            mf1dHtml ? `<span>主力净流 ${mf1dHtml}</span>` : "",
            mf5dHtml ? `<span>5日主力 ${mf5dHtml}</span>` : "",
            w.pos_20d_pct != null ? `<span>20日分位 <b>${fmtNum(w.pos_20d_pct, 1)}%</b></span>` : "",
            w.vwap_20d != null ? `<span>20日均成本 <b>${fmtNum(w.vwap_20d)}</b>${w.bias_vwap20_pct != null ? ` <span class="${pctCls(w.bias_vwap20_pct)}">(${fmtPct(w.bias_vwap20_pct)})</span>` : ""}</span>` : "",
            w.ma_alignment ? `<span>均线 <b>${esc(w.ma_alignment)}</b></span>` : "",
            w.lhb ? `<span class="up-text"><b>龙虎榜</b></span>` : "",
          ].filter(Boolean).join("");
          const alertBox = w.alert_message ? `<div class="${(w.alert_status || "").includes("stop_loss") ? "float-warn" : "alert-tp"}">预警：${esc(w.alert_message)}</div>` : "";
          let floatBox = (w.upcoming_floats || []).length
            ? `<div class="float-warn">解禁提醒：${esc(w.upcoming_floats[0].float_date)} 占比 ${fmtNum(w.upcoming_floats[0].float_ratio_pct)}%</div>`
            : `<div class="float-ok">排雷扫描：未来 60 天无限售股解禁</div>`;
          if ((w.holder_reductions || []).length) {
            const hr0 = w.holder_reductions[0];
            floatBox += `<div class="float-warn">减持提醒：${esc(hr0.ann_date)} ${esc(hr0.holder_name)} 减持 ${fmtNum(hr0.change_ratio_pct)}%</div>`;
          }
          if (w.latest_forecast && w.latest_forecast.is_negative) {
            const fc = w.latest_forecast;
            floatBox += `<div class="float-warn">业绩预告：${esc(fc.ann_date)} ${esc(fc.type)} (${fc.p_change_min ?? "--"}%~${fc.p_change_max ?? "--"}%)</div>`;
          }
          const levelsBox = (wc.support_level != null || wc.resistance_level != null)
            ? `<div class="wl-levels"><span>参考支撑：<b>${wc.support_level != null ? fmtNum(wc.support_level) : "-"}</b></span><span>参考压力：<b>${wc.resistance_level != null ? fmtNum(wc.resistance_level) : "-"}</b></span></div>`
            : "";
          const techBody = `<div class="stock-tech"><strong>技术分析：</strong>${esc(resolveTechText(wc, "待补充 AI 技术分析"))}</div>`;
          const probBox = renderTrendProbBox(wc.trend_prob, wc.trend_note);
          const userNoteBox = w.user_note ? `<div class="wl-user-note">备注：${esc(w.user_note)}</div>` : "";
          const metaLine = (wc.engine || wc.updated_at)
            ? `<div class="wl-ai-meta"><span>引擎：${esc(wc.engine || "AI 复盘")}</span><span>${esc(wc.updated_at || "")}</span></div>`
            : "";
          return `
            <div class="stock-card">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
                <div><strong>${esc(w.name)}</strong> <span class="muted-xs">${esc(w.symbol)}</span></div>
                <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                  <button class="mini-btn btn-jump-intraday" data-code="${esc(w.symbol)}" data-name="${esc(w.name)}" title="切到盘中看分时">📈 看分时</button>
                  <button class="mini-btn btn-wl-ai-one" data-code="${esc(w.symbol)}" title="单独刷新该股技术分析">✨ 点评</button>
                  ${renderProbBadge(wc.trend_prob)}
                  <span class="badge ${(w.pct_chg || 0) >= 0 ? "badge-up" : "badge-down"}">${esc(wc.status_tag || w.industry)}</span>
                </div>
              </div>
              <div class="stock-metrics">
                <span>收盘 <b>${fmtNum(w.close)}</b></span>
                <span class="${pctCls(w.pct_chg)}">涨跌 <b>${fmtPct(w.pct_chg)}</b></span>
                <span>成交 <b>${fmtNum(w.amount_yi)}亿</b></span>
                <span>PE <b>${w.pe_ttm ?? "-"}</b></span>
                <span>MA5/20 <b>${fmtNum(w.ma5)}/${fmtNum(w.ma20)}</b></span>
                ${extraMetrics}
                ${pnl} ${tpSl}
              </div>
              ${levelsBox}
              ${alertBox}
              ${floatBox}
              ${techBody}
              ${userNoteBox}
              ${probBox}
              ${metaLine}
            </div>
          `;
        }).join("")}</div>`
      : `<div class="callout">暂无自选股，点击右上角「编辑自选股」快速添加。</div>`;

    document.querySelectorAll(".btn-wl-ai-one").forEach((btn) => {
      btn.onclick = () => runWatchlistAi([btn.dataset.code], btn);
    });

    // Section 7
    $("prevReviewBox").innerHTML = ana.prev_prediction_review ? `<div class="note-box"><strong>前日预判复盘：</strong>${esc(ana.prev_prediction_review)}</div>` : "";

    const t0 = rep.intraday_t0 || null;
    const t0Box = $("intradayT0ReviewBox");
    if (t0Box) {
      if (t0 && t0.available) {
        const s30 = t0.summary_30d || {};
        const ds = t0.day_summary || {};
        const bs = (s30.by_side || {});
        const hr30 = s30.hit_rate_pct != null ? `${s30.hit_rate_pct}%` : "--";
        const ar30 = s30.avg_ret_pct != null ? `${s30.avg_ret_pct >= 0 ? "+" : ""}${s30.avg_ret_pct}%` : "--";
        const arDay = ds.avg_ret_pct != null ? `${ds.avg_ret_pct >= 0 ? "+" : ""}${ds.avg_ret_pct}%` : "--";
        t0Box.innerHTML = `<div class="t0-review-grid">
          <div class="mini-kpi-card"><div class="kpi-label">当日 T+0 信号</div><div class="kpi-val">${ds.total_signals || 0} 笔</div><div class="muted-xs">已评 ${ds.evaluated || 0} / 命中 ${ds.hits || 0} / 均收益 ${arDay}</div></div>
          <div class="mini-kpi-card"><div class="kpi-label">近 30 日绝对收益命中率</div><div class="kpi-val">${hr30}</div><div class="muted-xs">已评 ${s30.evaluated || 0} 笔（命中 ${s30.hits || 0} / 反向 ${s30.misses || 0}）</div></div>
          <div class="mini-kpi-card"><div class="kpi-label">近 30 日均值绝对收益</div><div class="kpi-val ${pctCls(s30.avg_ret_pct)}">${ar30}</div><div class="muted-xs">低吸 ${bs.buy?.hit_rate_pct ?? "--"}% (${bs.buy?.evaluated || 0})｜高抛 ${bs.sell?.hit_rate_pct ?? "--"}% (${bs.sell?.evaluated || 0})</div></div>
        </div>`;
      } else {
        t0Box.innerHTML = `<div class="muted-xs">暂未检测到盘中 T+0 信号记录库。</div>`;
      }
    }

    const abt = rep.ai_backtest || null;
    const abtBox = $("aiBacktestBox");
    if (abtBox) {
      const wlBt = (abt && abt.watchlist_ai) || {};
      const pkBt = (abt && abt.potential_picks) || {};
      const fmtRow = (label, r, extra) => {
        if (!r || !r.count) return `<tr><td>${label}</td><td>0</td><td>--</td><td>--</td><td>${extra}</td></tr>`;
        return `<tr><td>${label}</td><td>${r.count}</td><td>${fmtNum(r.win_rate_pct, 1)}%</td><td class="${pctCls(r.avg_ret_pct)}"><b>${fmtPct(r.avg_ret_pct)}</b></td><td>${extra}</td></tr>`;
      };
      const wlRows = [
        fmtRow("自选 AI · T+1", wlBt.t1, wlBt.t1?.bull_call_count ? `看涨(≥50%) ${wlBt.t1.bull_win_rate_pct ?? "--"}% (${wlBt.t1.bull_call_count})` : "-"),
        fmtRow("自选 AI · T+3", wlBt.t3, wlBt.t3?.bull_call_count ? `看涨(≥50%) ${wlBt.t3.bull_win_rate_pct ?? "--"}% (${wlBt.t3.bull_call_count})` : "-"),
        fmtRow("自选 AI · T+5", wlBt.t5, wlBt.support_checks ? `3日支撑守住率 ${wlBt.support_hold_rate_pct}% (${wlBt.support_checks})` : "-"),
        fmtRow("潜力精选 · T+1", pkBt.t1, pkBt.t1?.profit_loss_ratio != null ? `盈亏比 ${pkBt.t1.profit_loss_ratio}` : "-"),
        fmtRow("潜力精选 · T+3", pkBt.t3, pkBt.t3?.profit_loss_ratio != null ? `盈亏比 ${pkBt.t3.profit_loss_ratio}` : "-"),
        fmtRow("潜力精选 · T+5", pkBt.t5, pkBt.t5?.profit_loss_ratio != null ? `盈亏比 ${pkBt.t5.profit_loss_ratio}` : "-"),
      ].join("");
      abtBox.innerHTML = `<div class="table-wrap"><table><thead><tr><th>维度 / 周期</th><th>样本数</th><th>胜率</th><th>均值绝对收益</th><th>校准明细</th></tr></thead><tbody>${wlRows}</tbody></table></div>`;
    }

    const bt = data.picks_backtest || [];
    $("backtestContainer").innerHTML = bt.length
      ? `<div class="table-wrap"><table><thead><tr><th>推荐日期</th><th>平均收益</th><th>胜率</th><th>个股明细</th></tr></thead><tbody>${bt.map((b) => `<tr><td>${esc(b.pick_date)}</td><td class="${pctCls(b.avg_return_pct)}"><b>${fmtPct(b.avg_return_pct)}</b></td><td>${fmtNum(b.win_rate_pct, 1)}%</td><td>${(b.stocks || []).map((s) => `${esc(s.name)}(${fmtPct(s.return_pct)})`).join("、")}</td></tr>`).join("")}</tbody></table></div>`
      : `<div class="note-box">暂无历史推荐回测记录。</div>`;

    const evs = ana.tomorrow_events || [];
    $("eventsContainer").innerHTML = evs.length
      ? `<ul class="event-list">${evs.map((e) => `<li>${esc(e)}</li>`).join("")}</ul>`
      : `<div class="muted-xs">暂无特殊重大日历事件。</div>`;

    document.querySelectorAll(".btn-jump-intraday").forEach((btn) => {
      btn.onclick = () => {
        if (window.parent && window.parent !== window) {
          window.parent.postMessage({ type: "open-intraday-stock", code: btn.dataset.code, name: btn.dataset.name || "" }, window.location.origin);
        } else {
          toast("请从「A股全天候工作台」主窗口打开以联动盘中分时");
        }
      };
    });

    renderCharts(data);
  }

  function ensureChart(key, elId) {
    if (!state.charts[key]) {
      state.charts[key] = echarts.init($(elId));
    }
    return state.charts[key];
  }

  function renderCharts(data) {
    if (typeof echarts === "undefined") return;
    const isDark = state.theme === "dark";
    const textColor = isDark ? "#cbd5e1" : "#334155";
    const splitColor = isDark ? "rgba(148,163,184,0.14)" : "rgba(15,23,42,0.08)";

    // 1. Hero 10d Turnover + Median
    const t10 = (data.market_breadth || {}).turnover_10d || [];
    const cTurnover = ensureChart("turnover", "chartTurnover");
    cTurnover.setOption({
      tooltip: { trigger: "axis" },
      grid: { left: 42, right: 42, top: 20, bottom: 24 },
      xAxis: { type: "category", data: t10.map((x) => x.label), axisLabel: { color: "#cbd5e1", fontSize: 11 }, axisLine: { lineStyle: { color: "#475569" } } },
      yAxis: [
        { type: "value", name: "亿元", nameTextStyle: { color: "#94a3b8", fontSize: 10 }, splitLine: { lineStyle: { color: "rgba(255,255,255,0.08)" } }, axisLabel: { color: "#94a3b8", fontSize: 10, formatter: (v) => (v >= 10000 ? (v / 10000).toFixed(1) + "万" : v) } },
        { type: "value", name: "中位数%", nameTextStyle: { color: "#94a3b8", fontSize: 10 }, splitLine: { show: false }, axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value}%" } },
      ],
      series: [
        {
          name: "成交额(亿)",
          type: "bar",
          barMaxWidth: 22,
          data: t10.map((x) => ({
            value: x.amount_yi,
            itemStyle: { color: (x.pct_chg || 0) >= 0 ? "#ef4444" : "#22c55e", borderRadius: [4, 4, 0, 0] },
          })),
        },
        {
          name: "全A中位数%",
          type: "line",
          yAxisIndex: 1,
          smooth: true,
          data: t10.map((x) => x.median_pct_chg),
          lineStyle: { color: "#fbbf24", width: 2 },
          itemStyle: { color: "#fbbf24" },
        },
      ],
    }, true);

    // 2. Sentiment Cycle 20d
    const s20 = data.sentiment_series_20d || [];
    const cSent = ensureChart("sentiment", "chartSentiment");
    const sLabels = s20.map((x) => x.trade_date_iso.slice(5));
    if (state.sentMode === "effect") {
      cSent.setOption({
        tooltip: { trigger: "axis" },
        legend: { top: 0, textStyle: { color: textColor, fontSize: 11 } },
        grid: { left: 42, right: 44, top: 34, bottom: 42 },
        dataZoom: [{ type: "inside" }, { type: "slider", height: 14, bottom: 4 }],
        xAxis: { type: "category", data: sLabels, axisLabel: { color: textColor, fontSize: 11 } },
        yAxis: [
          { type: "value", name: "%", splitLine: { lineStyle: { color: splitColor } }, axisLabel: { color: textColor, fontSize: 11 } },
          { type: "value", name: "溢价/中位%", splitLine: { show: false }, axisLabel: { color: textColor, fontSize: 11 } },
        ],
        series: [
          { name: "封板率%", type: "line", smooth: true, data: s20.map((x) => x.seal_rate_pct), lineStyle: { width: 2.2, color: "#3b82f6" }, itemStyle: { color: "#3b82f6" } },
          { name: "连板晋级率%", type: "line", smooth: true, data: s20.map((x) => x.promotion_rate_pct), lineStyle: { width: 2, type: "dashed", color: "#a855f7" }, itemStyle: { color: "#a855f7" } },
          { name: "昨涨停溢价%", type: "bar", yAxisIndex: 1, barMaxWidth: 14, data: s20.map((x) => ({ value: x.prev_lu_avg_premium_pct, itemStyle: { color: (x.prev_lu_avg_premium_pct || 0) >= 0 ? "rgba(239,68,68,0.75)" : "rgba(34,197,94,0.75)" } })) },
          { name: "涨跌中位数%", type: "line", yAxisIndex: 1, smooth: true, data: s20.map((x) => x.median_pct_chg), lineStyle: { width: 2, color: "#f59e0b" }, itemStyle: { color: "#f59e0b" } },
        ],
      }, true);
    } else {
      cSent.setOption({
        tooltip: { trigger: "axis" },
        legend: { top: 0, textStyle: { color: textColor, fontSize: 11 } },
        grid: { left: 42, right: 40, top: 34, bottom: 42 },
        dataZoom: [{ type: "inside" }, { type: "slider", height: 14, bottom: 4 }],
        xAxis: { type: "category", data: sLabels, axisLabel: { color: textColor, fontSize: 11 } },
        yAxis: [
          { type: "value", name: "家数", splitLine: { lineStyle: { color: splitColor } }, axisLabel: { color: textColor, fontSize: 11 } },
          { type: "value", name: "最高板", splitLine: { show: false }, minInterval: 1, axisLabel: { color: textColor, fontSize: 11 } },
        ],
        series: [
          { name: "涨停家数", type: "bar", barMaxWidth: 14, data: s20.map((x) => x.limit_up_count), itemStyle: { color: "#ef4444" } },
          { name: "跌停家数", type: "bar", barMaxWidth: 14, data: s20.map((x) => x.limit_down_count), itemStyle: { color: "#22c55e" } },
          { name: "炸板家数", type: "line", smooth: true, data: s20.map((x) => x.broken_limit_count), lineStyle: { color: "#f59e0b", width: 2 }, itemStyle: { color: "#f59e0b" } },
          { name: "最高连板", type: "line", yAxisIndex: 1, data: s20.map((x) => x.max_board_height), lineStyle: { color: "#3b82f6", width: 2 }, itemStyle: { color: "#3b82f6" } },
        ],
      }, true);
    }

    // 3. Theme Rotation Heatmap 10d
    const hm = data.theme_heatmap_10d || { dates: [], themes: [] };
    const themes = (hm.themes || []).slice().reverse();
    const dates = hm.dates || [];
    const points = [];
    for (let y = 0; y < themes.length; y++) {
      const vals = themes[y].values || [];
      for (let x = 0; x < dates.length; x++) {
        points.push([x, y, vals[x] !== null && vals[x] !== undefined ? vals[x] : "-"]);
      }
    }
    const cHeat = ensureChart("heatmap", "chartHeatmap");
    cHeat.setOption({
      tooltip: {
        position: "top",
        formatter: (p) => {
          const t = themes[p.value[1]];
          const val = p.value[2];
          return `<b>${esc(t.name)}</b> (${esc(dates[p.value[0]])})<br/>当日涨跌：<b>${val === "-" ? "-" : fmtPct(val)}</b><br/>10日累计：<b>${fmtPct(t.cum_10d_pct)}</b>（${t.hits_10d}次前20）`;
        },
      },
      grid: { left: 108, right: 16, top: 10, bottom: 28 },
      xAxis: { type: "category", data: dates, splitArea: { show: true }, axisLabel: { color: textColor, fontSize: 10.5 } },
      yAxis: { type: "category", data: themes.map((t) => t.name), splitArea: { show: true }, axisLabel: { color: textColor, fontSize: 11 } },
      visualMap: {
        show: false,
        min: -4,
        max: 4,
        inRange: { color: ["#16a34a", "#4ade80", isDark ? "#1e293b" : "#f8fafc", "#f87171", "#dc2626"] },
      },
      series: [{
        type: "heatmap",
        data: points,
        label: { show: true, fontSize: 10, color: textColor, formatter: (p) => (p.value[2] === "-" ? "" : Number(p.value[2]).toFixed(1)) },
        emphasis: { itemStyle: { shadowBlur: 6, shadowColor: "rgba(0,0,0,0.4)" } },
      }],
    }, true);
    cHeat.off("click");
    cHeat.on("click", (p) => {
      if (p.value && themes[p.value[1]]) {
        runGlobalSearch(themes[p.value[1]].name);
      }
    });
  }

  async function copyPrompt() {
    if (!state.currentReport?.ai_prompt) return;
    try {
      await navigator.clipboard.writeText(state.currentReport.ai_prompt);
      toast("已复制当前日期 AI 复盘提示词到剪贴板");
    } catch (_) {
      toast("复制失败，请检查系统剪贴板权限");
    }
  }

  async function runGlobalSearch(q) {
    const kw = q.trim();
    if (!kw) return;
    try {
      const res = await api(`/api/search?q=${encodeURIComponent(kw)}`);
      $("searchModalTitle").textContent = `检索：“${kw}”（${res.results.length} 条）`;
      $("searchResultsList").innerHTML = res.results.length
        ? res.results.map((r) => `<div class="search-item" data-date="${esc(r.date)}"><div style="display:flex;justify-content:space-between;margin-bottom:4px;"><strong>${esc(r.date)} · ${esc(r.title)}</strong><span class="badge badge-blue">${esc(r.source)}</span></div><div class="muted-xs">${esc(r.snippet)}</div></div>`).join("")
        : `<div class="muted-xs">未找到匹配记录。</div>`;
      $("searchResultsList").querySelectorAll(".search-item").forEach((el) => {
        el.onclick = () => {
          $("modalSearch").classList.add("hidden");
          loadReport(el.dataset.date).catch((e) => {
            console.error(e);
            toast("加载复盘失败：" + e.message);
          });
        };
      });
      $("modalSearch").classList.remove("hidden");
    } catch (e) {
      toast("检索失败：" + e.message);
    }
  }

  // Watchlist Modal
  async function openWatchlistModal() {
    try {
      const res = await api("/api/watchlist");
      state.wlDraft = (res.items || []).map((x) => ({ ...x }));
      renderWlTable();
      $("modalWatchlist").classList.remove("hidden");
    } catch (e) {
      toast("加载自选股失败：" + e.message);
    }
  }

  function renderWlTable() {
    $("wlEditBody").innerHTML = state.wlDraft.map((row, idx) => `
      <tr data-idx="${idx}">
        <td><input data-f="name" value="${esc(row.name || "")}" /></td>
        <td><input data-f="symbol" value="${esc(row.symbol || "")}" style="width:74px;" /></td>
        <td><input data-f="cost_price" type="number" step="0.01" value="${row.cost_price ?? ""}" /></td>
        <td><input data-f="position" value="${esc(row.position || "")}" placeholder="如3成仓" /></td>
        <td><input data-f="take_profit_price" type="number" step="0.01" value="${row.take_profit_price ?? ""}" /></td>
        <td><input data-f="stop_loss_price" type="number" step="0.01" value="${row.stop_loss_price ?? ""}" /></td>
        <td><input data-f="user_note" value="${esc(row.user_note || "")}" /></td>
        <td class="muted-xs">${row.close != null ? `${fmtNum(row.close)} (${fmtPct(row.pct_chg)})` : "-"}</td>
        <td><button class="mini-btn btn-del-wl" data-idx="${idx}">删</button></td>
      </tr>
    `).join("");

    $("wlEditBody").querySelectorAll("input").forEach((inp) => {
      inp.oninput = () => {
        const idx = Number(inp.closest("tr").dataset.idx);
        const f = inp.dataset.f;
        let v = inp.value;
        if (["cost_price", "take_profit_price", "stop_loss_price"].includes(f)) {
          v = v === "" ? null : Number(v);
        }
        state.wlDraft[idx][f] = v;
      };
    });
    $("wlEditBody").querySelectorAll(".btn-del-wl").forEach((btn) => {
      btn.onclick = () => {
        state.wlDraft.splice(Number(btn.dataset.idx), 1);
        renderWlTable();
      };
    });
  }

  let wlSearchTimer = null;
  function initWlAutocomplete() {
    const inp = $("wlSearchInput");
    const dd = $("wlSearchDropdown");
    inp.oninput = () => {
      clearTimeout(wlSearchTimer);
      const q = inp.value.trim();
      if (!q) { dd.classList.add("hidden"); return; }
      wlSearchTimer = setTimeout(async () => {
        try {
          const res = await api(`/api/stocks/search?q=${encodeURIComponent(q)}`);
          if (!res.items.length) { dd.classList.add("hidden"); return; }
          dd.innerHTML = res.items.map((s) => `<div class="ac-item" data-json='${esc(JSON.stringify(s))}'><span><b>${esc(s.name)}</b> (${esc(s.symbol)})</span><span class="muted-xs">${esc(s.industry || "")}</span></div>`).join("");
          dd.querySelectorAll(".ac-item").forEach((el) => {
            el.onclick = () => {
              const s = JSON.parse(el.dataset.json);
              if (!state.wlDraft.some((x) => x.symbol === s.symbol)) {
                state.wlDraft.push({ name: s.name, symbol: s.symbol, ts_code: s.ts_code, cost_price: null, position: "", take_profit_price: null, stop_loss_price: null, user_note: "" });
                renderWlTable();
              }
              inp.value = "";
              dd.classList.add("hidden");
            };
          });
          dd.classList.remove("hidden");
        } catch (_) {}
      }, 180);
    };
  }

  async function saveWatchlist() {
    try {
      await api("/api/watchlist", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: state.wlDraft }),
      });
      $("modalWatchlist").classList.add("hidden");
      toast("已保存到 watchlist.md");
      if (window.parent && window.parent !== window) {
        window.parent.postMessage({ type: "watchlist-updated" }, window.location.origin);
      }
      if ($("chkRefreshAfterWl").checked && state.currentDate) {
        openTasksModal(state.currentDate, true);
      }
    } catch (e) {
      toast("保存自选股失败：" + e.message);
    }
  }

  // Tasks Modal
  function openTasksModal(targetDate = null, autoRun = false) {
    const d = targetDate || state.currentDate || (state.datesInfo?.today_iso || new Date().toISOString().slice(0, 10));
    $("taskDateInput").value = d;
    const miss = state.datesInfo?.missing_dates || [];
    const dataOnly = state.datesInfo?.data_only_dates || [];
    const allPending = [...miss, ...dataOnly];
    $("taskMissingChips").innerHTML = allPending.slice(0, 8).map((x) => `<button class="mini-btn chip-date" data-date="${esc(x)}">填入 ${esc(x)}</button>`).join("");
    $("taskMissingChips").querySelectorAll(".chip-date").forEach((b) => {
      b.onclick = () => { $("taskDateInput").value = b.dataset.date; };
    });
    if ($("syncMissingSummary")) {
      const totalPending = new Set(allPending).size;
      $("syncMissingSummary").textContent = totalPending > 0
        ? `检测到 ${miss.length} 天缺行情/报告、${dataOnly.length} 天待补 AI 复盘，点击右侧按钮一键按序全部补齐。`
        : "最近 20 个交易日的数据、AI 复盘与报告已完整（也可点右侧按钮检查今日盘后）。";
    }
    $("taskLogBox").textContent = "等待执行...";
    $("taskStatusBadge").textContent = "空闲";
    $("modalTasks").classList.remove("hidden");
    if (autoRun) startTask();
  }

  function _attachTaskStream(job_id, onDoneFocusDate = null) {
    if (state.activeEventSource) {
      try { state.activeEventSource.close(); } catch (_) {}
      state.activeEventSource = null;
    }
    const tokQ = LOCAL_TOKEN ? `?token=${encodeURIComponent(LOCAL_TOKEN)}` : "";
    const es = new EventSource(`/api/tasks/${job_id}/stream${tokQ}`);
    state.activeEventSource = es;
    es.onmessage = async (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "log") {
        const box = $("taskLogBox");
        box.textContent += msg.line + "\n";
        box.scrollTop = box.scrollHeight;
      } else if (msg.type === "status") {
        es.close();
        if (state.activeEventSource === es) state.activeEventSource = null;
        $("btnStartTask").disabled = false;
        if ($("btnSyncMissingAll")) $("btnSyncMissingAll").disabled = false;
        $("taskStatusBadge").textContent = msg.status === "done" ? "已完成" : "失败";
        toast(msg.status === "done" ? "任务执行完成" : `任务失败: ${msg.error || ""}`);
        await loadDates(false);
        const targetD = onDoneFocusDate || state.currentDate;
        if (msg.status === "done" && targetD) await loadReport(targetD);
      }
    };
    es.onerror = () => {
      es.close();
      if (state.activeEventSource === es) state.activeEventSource = null;
      $("btnStartTask").disabled = false;
      if ($("btnSyncMissingAll")) $("btnSyncMissingAll").disabled = false;
      $("taskStatusBadge").textContent = "连接中断";
    };
  }

  async function startTask() {
    const date = $("taskDateInput").value;
    const mode = $("taskModeSelect").value;
    const force = $("taskForceCheck").checked;
    const ai_mode = $("taskAiModeSelect") ? $("taskAiModeSelect").value : "full";
    $("btnStartTask").disabled = true;
    if ($("btnSyncMissingAll")) $("btnSyncMissingAll").disabled = true;
    $("taskStatusBadge").textContent = "运行中...";
    $("taskLogBox").textContent = "";

    try {
      const { job_id } = await api("/api/tasks/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ date, mode, force, ai_mode }),
      });
      _attachTaskStream(job_id, date);
    } catch (e) {
      $("btnStartTask").disabled = false;
      if ($("btnSyncMissingAll")) $("btnSyncMissingAll").disabled = false;
      $("taskStatusBadge").textContent = "启动失败";
      toast(e.message);
    }
  }

  async function startSyncMissing() {
    if ($("modalTasks").classList.contains("hidden")) {
      openTasksModal(null, false);
    }
    const ai_mode = $("taskAiModeSelect") ? $("taskAiModeSelect").value : "full";
    $("btnStartTask").disabled = true;
    if ($("btnSyncMissingAll")) $("btnSyncMissingAll").disabled = true;
    $("taskStatusBadge").textContent = "批量补齐中...";
    $("taskLogBox").textContent = "正在扫描缺失交易日并编排补齐队列...\n";

    try {
      const res = await api("/api/tasks/sync-missing", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ai_mode }),
      });
      if (res.status === "up_to_date" || !res.job_id) {
        $("btnStartTask").disabled = false;
        if ($("btnSyncMissingAll")) $("btnSyncMissingAll").disabled = false;
        $("taskStatusBadge").textContent = "已完整";
        $("taskLogBox").textContent += (res.message || "无需补充。") + "\n";
        toast(res.message || "数据与复盘已完整");
        return;
      }
      const focusDate = (res.dates && res.dates.length) ? res.dates[res.dates.length - 1] : state.currentDate;
      _attachTaskStream(res.job_id, focusDate);
    } catch (e) {
      $("btnStartTask").disabled = false;
      if ($("btnSyncMissingAll")) $("btnSyncMissingAll").disabled = false;
      $("taskStatusBadge").textContent = "启动失败";
      toast("批量补齐失败：" + e.message);
    }
  }

  async function runFullAiReview(triggerBtn = null) {
    if (!state.currentDate) {
      toast("请先选择交易日期");
      return;
    }
    if (state.fullAiBusy) {
      toast("正在生成全市场 AI 复盘，请稍候...");
      return;
    }
    state.fullAiBusy = true;
    const topBtn = $("btnRunFullAi");
    const origTop = topBtn ? topBtn.textContent : "";
    const origTrig = triggerBtn ? triggerBtn.textContent : "";
    if (topBtn) { topBtn.disabled = true; topBtn.textContent = "⏳ AI 复盘中..."; }
    if (triggerBtn && triggerBtn !== topBtn) { triggerBtn.disabled = true; triggerBtn.textContent = "⏳ AI 复盘中..."; }

    try {
      const res = await api(`/api/ai/review/${state.currentDate}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (res.skipped) {
        toast(`${state.currentDate} 为非交易日，已跳过`);
      } else {
        const fb = res.fallback_reason ? `（已降级：${res.fallback_reason}）` : "";
        toast(`全市场 + 自选股 AI 复盘已生成 · ${res.engine}${fb}`);
      }
      await loadDates(false);
      await loadReport(state.currentDate);
    } catch (e) {
      toast("AI 复盘失败：" + e.message);
    } finally {
      state.fullAiBusy = false;
      if (topBtn) { topBtn.disabled = false; topBtn.textContent = origTop; }
      if (triggerBtn && triggerBtn !== topBtn) { triggerBtn.disabled = false; triggerBtn.textContent = origTrig; }
    }
  }

  // Watchlist AI Review & Config
  async function loadAiStatus() {
    try {
      const st = await api("/api/ai/status");
      state.aiStatus = st;
      if ($("wlAiEngineBadge")) {
        $("wlAiEngineBadge").textContent = `AI: ${st.active_engine || "未知"}`;
      }
    } catch (_) {
      if ($("wlAiEngineBadge")) $("wlAiEngineBadge").textContent = "AI: 规则兜底";
    }
  }

  async function runWatchlistAi(symbols = null, triggerBtn = null) {
    if (!state.currentDate) {
      toast("请先选择交易日期");
      return;
    }
    if (state.wlAiBusy) {
      toast("正在生成 AI 点评，请稍候...");
      return;
    }
    state.wlAiBusy = true;
    const allBtn = $("btnRunWlAiAll");
    const origAllTxt = allBtn ? allBtn.textContent : "";
    const origTrigTxt = triggerBtn ? triggerBtn.textContent : "";
    if (allBtn) { allBtn.disabled = true; allBtn.textContent = "⏳ AI 点评中..."; }
    if (triggerBtn && triggerBtn !== allBtn) { triggerBtn.disabled = true; triggerBtn.textContent = "⏳"; }

    try {
      const res = await api(`/api/watchlist/ai-review/${state.currentDate}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symbols }),
      });
      const fb = res.fallback_reason ? `（已降级：${res.fallback_reason}）` : "";
      toast(`已生成 ${res.count || 0} 只自选股点评 · ${res.engine}${fb}`);
      await loadDates(false);
      await loadReport(state.currentDate);
    } catch (e) {
      toast("AI 点评失败：" + e.message);
    } finally {
      state.wlAiBusy = false;
      if (allBtn) { allBtn.disabled = false; allBtn.textContent = origAllTxt; }
      if (triggerBtn && triggerBtn !== allBtn) { triggerBtn.disabled = false; triggerBtn.textContent = origTrigTxt; }
    }
  }

  async function openAiConfigModal() {
    await loadAiStatus();
    const st = state.aiStatus || {};
    $("aiProviderSelect").value = st.provider || "auto";
    $("aiGeminiKeyInput").value = "";
    $("aiGeminiKeyHint").textContent = st.has_gemini_key ? `（已配 ${st.gemini_key_masked}）` : "（未配置）";
    $("aiGeminiModelInput").value = st.gemini_model || "gemini-2.5-flash";
    $("aiGeminiBaseInput").value = st.gemini_base_url || "https://generativelanguage.googleapis.com";
    $("aiOpenaiKeyInput").value = "";
    $("aiOpenaiKeyHint").textContent = st.has_openai_key ? `（已配 ${st.openai_key_masked}）` : "（未配置）";
    $("aiOpenaiBaseInput").value = st.openai_base_url || "https://api.openai.com/v1";
    $("aiOpenaiModelInput").value = st.openai_model || "gpt-4o-mini";
    $("aiOllamaBaseInput").value = st.ollama_base_url || "http://127.0.0.1:11434";
    $("aiOllamaModelInput").value = st.ollama_model || "";
    $("aiOllamaStatusHint").textContent = st.ollama_online ? `（在线：${(st.ollama_models || []).slice(0, 2).join(", ") || "就绪"}）` : "（离线）";
    $("aiActiveEngineLabel").textContent = `当前引擎：${st.active_engine || "-"}`;
    $("modalAiConfig").classList.remove("hidden");
  }

  async function saveAiConfig() {
    const payload = {
      provider: $("aiProviderSelect").value,
      gemini_model: $("aiGeminiModelInput").value.trim(),
      gemini_base_url: $("aiGeminiBaseInput").value.trim(),
      openai_base_url: $("aiOpenaiBaseInput").value.trim(),
      openai_model: $("aiOpenaiModelInput").value.trim(),
      ollama_base_url: $("aiOllamaBaseInput").value.trim(),
      ollama_model: $("aiOllamaModelInput").value.trim(),
    };
    const gk = $("aiGeminiKeyInput").value.trim();
    const ok = $("aiOpenaiKeyInput").value.trim();
    if (gk) payload.gemini_api_key = gk;
    if (ok) payload.openai_api_key = ok;

    try {
      const st = await api("/api/ai/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.aiStatus = st;
      if ($("wlAiEngineBadge")) $("wlAiEngineBadge").textContent = `AI: ${st.active_engine || "未知"}`;
      $("modalAiConfig").classList.add("hidden");
      toast(`AI 引擎配置已保存（当前：${st.active_engine}）`);
    } catch (e) {
      toast("保存 AI 配置失败：" + e.message);
    }
  }

  // Auto Sync Polling
  async function pollAutoSyncStatus() {
    clearTimeout(state.autoSyncPollTimer);
    let nextMs = 30000;
    try {
      const st = await api("/api/tasks/auto-sync/status");
      state.autoSync = st;
      if ($("chkAutoSyncEnabled")) {
        $("chkAutoSyncEnabled").checked = Boolean(st.enabled);
      }

      const bar = $("autoSyncBar");
      const barTxt = $("autoSyncBarText");
      if (st.running) {
        nextMs = 3000;
        const p = st.progress || {};
        const stepStr = p.total ? `（${p.current || 0}/${p.total} · ${p.current_date || "-"} · ${p.phase || "处理中"}）` : "";
        if (bar && barTxt) {
          barTxt.textContent = `⚡ 正在后台自动补齐缺失数据与云端 AI 复盘${stepStr}`;
          bar.classList.remove("hidden");
        }
        const completed = st.completed_dates || [];
        if (completed.length > state.lastAutoCompletedCount) {
          const newlyDone = completed.slice(state.lastAutoCompletedCount);
          state.lastAutoCompletedCount = completed.length;
          await loadDates(false);
          if (newlyDone.includes(state.currentDate) || !state.currentReport?.has_data) {
            await loadReport(state.currentDate || newlyDone[newlyDone.length - 1]);
          }
        }
        state.wasAutoRunning = true;
      } else {
        if (bar) bar.classList.add("hidden");
        if (state.wasAutoRunning) {
          state.wasAutoRunning = false;
          state.lastAutoCompletedCount = 0;
          await loadDates(false);
          if (state.currentDate) await loadReport(state.currentDate);
          toast("后台自动补齐已完成");
        }
      }
    } catch (_) {
      nextMs = 30000;
    }
    if (document.hidden && nextMs === 30000) {
      nextMs = 60000;
    }
    state.autoSyncPollTimer = setTimeout(pollAutoSyncStatus, nextMs);
  }

  async function viewAutoSyncLog() {
    const st = state.autoSync;
    openTasksModal(null, false);
    if (st && st.running && st.active_job_id) {
      $("btnStartTask").disabled = true;
      if ($("btnSyncMissingAll")) $("btnSyncMissingAll").disabled = true;
      $("taskStatusBadge").textContent = "自动补齐中...";
      $("taskLogBox").textContent = "";
      _attachTaskStream(st.active_job_id, state.currentDate);
    }
  }

  // Notes
  async function saveCurrentNote() {
    if (!state.currentDate) return;
    $("noteStatus").textContent = "保存中...";
    try {
      await api(`/api/notes/${state.currentDate}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: $("noteEditor").value }),
      });
      state.noteDirty = false;
      $("noteStatus").textContent = `已保存 (${new Date().toLocaleTimeString()})`;
      toast("复盘日记已保存");
      loadDates(false);
    } catch (e) {
      $("noteStatus").textContent = "保存失败";
      toast("保存日记失败：" + e.message);
    }
  }

  function bindEvents() {
    applyTheme(state.theme);
    $("btnTheme").onclick = () => applyTheme(state.theme === "dark" ? "light" : "dark");
    $("btnToggleSidebar").onclick = () => $("sidebar").classList.toggle("hidden");
    $("btnRefreshDates").onclick = () => loadDates(false);
    $("btnCopyPrompt").onclick = copyPrompt;
    if ($("btnRunFullAi")) $("btnRunFullAi").onclick = () => runFullAiReview($("btnRunFullAi"));
    if ($("btnSyncMissingAll")) $("btnSyncMissingAll").onclick = startSyncMissing;
    if ($("btnEmptySyncAll")) $("btnEmptySyncAll").onclick = startSyncMissing;
    if ($("btnViewAutoSyncLog")) $("btnViewAutoSyncLog").onclick = viewAutoSyncLog;
    if ($("chkAutoSyncEnabled")) {
      $("chkAutoSyncEnabled").onchange = async () => {
        try {
          const st = await api("/api/tasks/auto-sync/config", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled: $("chkAutoSyncEnabled").checked }),
          });
          state.autoSync = st;
          toast(st.enabled ? "已开启启动与盘后自动静默补齐" : "已关闭自动静默补齐");
          if (st.enabled) {
            clearTimeout(state.autoSyncPollTimer);
            state.autoSyncPollTimer = setTimeout(pollAutoSyncStatus, 800);
          }
        } catch (e) {
          toast("保存自动补齐设置失败：" + e.message);
        }
      };
    }
    $("btnOpenWatchlist").onclick = openWatchlistModal;
    $("btnEditWlInline").onclick = openWatchlistModal;
    $("btnRunWlAiAll").onclick = () => runWatchlistAi(null, $("btnRunWlAiAll"));
    $("wlAiEngineBadge").onclick = openAiConfigModal;
    $("btnSaveAiConfig").onclick = saveAiConfig;
    $("btnAddWlManual").onclick = () => {
      state.wlDraft.push({ name: "", symbol: "", cost_price: null, position: "", take_profit_price: null, stop_loss_price: null, user_note: "" });
      renderWlTable();
    };
    $("btnSaveWatchlist").onclick = saveWatchlist;
    $("btnOpenTasks").onclick = () => openTasksModal();
    $("btnQuickFetch").onclick = () => openTasksModal(state.currentDate, false);
    $("btnStartTask").onclick = startTask;

    $("btnToggleNote").onclick = () => $("noteDrawer").classList.toggle("hidden");
    $("btnCloseNote").onclick = () => $("noteDrawer").classList.add("hidden");
    $("btnSaveNote").onclick = saveCurrentNote;
    $("btnInsertTpl").onclick = () => {
      const rep = state.currentReport || {};
      const ps = rep.portfolio_summary || {};
      const t0 = rep.intraday_t0 || {};
      const t0List = (t0.day_signals || []).slice(0, 6);
      const t0Lines = t0List.length
        ? t0List.map((s) => {
            const retTxt = s.realized_ret_pct != null ? ` | 30m ${Number(s.realized_ret_pct) >= 0 ? "+" : ""}${Number(s.realized_ret_pct).toFixed(2)}%` : "";
            return `- ${s.bar_time || s.time} ${s.name}(${s.code}) ${s.action}${retTxt}`;
          }).join("\n")
        : "- 当日无触发记录";
      const portLine = ps.stock_count
        ? `- 组合当日 ${ps.weighted_day_pct != null ? fmtPct(ps.weighted_day_pct) : "--"}｜累计绝对盈亏 ${ps.weighted_pnl_pct != null ? fmtPct(ps.weighted_pnl_pct) : "--"}｜止盈/止损预警 ${ps.alert_tp_count || 0}/${ps.alert_sl_count || 0}`
        : "- ";
      const tpl = `## 今日盘面得失\n- 主线判断：\n- 情绪节点：\n\n## 自选与持仓绝对收益\n${portLine}\n- \n\n## 盘中 T+0 信号复盘\n${t0Lines}\n\n## 明日应对预案\n- `;
      $("noteEditor").value = ($("noteEditor").value ? $("noteEditor").value + "\n\n" : "") + tpl;
      state.noteDirty = true;
      $("noteStatus").textContent = "未保存";
    };
    const _openWeekly = async (useLlm = false) => {
      const seq = ++state.weeklyReqSeq;
      const aiBtn = $("btnRunWeeklyAi");
      state.weeklyMarkdown = "";
      state.weeklyRange = "";
      $("modalWeekly").classList.remove("hidden");
      $("weeklySummaryBody").innerHTML = useLlm ? "正在调用 AI 提炼本周复盘总结..." : "正在汇总本周复盘数据...";
      $("weeklyMarkdownPre").classList.add("hidden");
      if (aiBtn) {
        aiBtn.disabled = true;
        aiBtn.textContent = useLlm ? "AI 提炼中..." : "✨ AI 提炼周报";
      }
      try {
        const dParam = state.currentDate ? `&date_iso=${encodeURIComponent(state.currentDate)}` : "";
        const w = await api(
          `/api/review/weekly?use_llm=${useLlm ? "true" : "false"}${dParam}`,
          useLlm ? { timeoutMs: 0 } : {}
        );
        if (seq !== state.weeklyReqSeq) return;
        state.weeklyMarkdown = w.markdown || "";
        state.weeklyRange = (w.week_start && w.week_end) ? `${w.week_start}_${w.week_end}` : (state.currentDate || "latest");
        $("weeklyModalTitle").textContent = `周度复盘总结（${w.week_start} ~ ${w.week_end}）`;
        $("weeklyEngineLabel").textContent = w.ai_engine ? `AI: ${w.ai_engine}` : "纯数据汇总";
        const aiBlock = w.ai_summary
          ? `<div class="note-box"><strong>AI 周度总结：</strong>${esc(w.ai_summary)}</div>`
          : (w.ai_error
            ? `<div class="float-warn">AI 提炼未完成：${esc(w.ai_error)}（已展示纯数据汇总）</div>`
            : "");
        $("weeklySummaryBody").innerHTML = `${aiBlock}<div class="callout">${esc(w.rule_summary || "")}</div>`;
        $("weeklyMarkdownPre").textContent = state.weeklyMarkdown;
        $("weeklyMarkdownPre").classList.remove("hidden");
      } catch (err) {
        if (seq !== state.weeklyReqSeq) return;
        $("weeklySummaryBody").innerHTML = `<div class="float-warn">加载失败：${esc(err.message)}</div>`;
      } finally {
        if (seq === state.weeklyReqSeq && aiBtn) {
          aiBtn.disabled = false;
          aiBtn.textContent = "✨ AI 提炼周报";
        }
      }
    };
    if ($("btnOpenWeekly")) $("btnOpenWeekly").onclick = () => _openWeekly(false);
    if ($("btnRunWeeklyAi")) $("btnRunWeeklyAi").onclick = () => _openWeekly(true);
    if ($("btnCopyWeeklyMd")) {
      $("btnCopyWeeklyMd").onclick = async () => {
        if (!state.weeklyMarkdown) return;
        try {
          await navigator.clipboard.writeText(state.weeklyMarkdown);
          toast("已复制周度复盘 Markdown");
        } catch (_) {
          toast("复制失败，请手动选中复制");
        }
      };
    }
    if ($("btnExportWeeklyMd")) {
      $("btnExportWeeklyMd").onclick = () => {
        if (!state.weeklyMarkdown) return;
        const blob = new Blob([state.weeklyMarkdown], { type: "text/markdown;charset=utf-8;" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `周复盘_${state.weeklyRange || state.currentDate || "latest"}.md`;
        a.click();
        URL.revokeObjectURL(a.href);
        toast("已导出周度复盘 Markdown");
      };
    }
    $("noteEditor").oninput = () => {
      state.noteDirty = true;
      $("noteStatus").textContent = "未保存 (Ctrl+S)";
    };
    window.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s" && !$("noteDrawer").classList.contains("hidden")) {
        e.preventDefault();
        saveCurrentNote();
      }
    });

    $("globalSearchInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") runGlobalSearch(e.target.value);
    });

    document.querySelectorAll("[data-sent-mode]").forEach((btn) => {
      btn.onclick = () => {
        document.querySelectorAll("[data-sent-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.sentMode = btn.dataset.sentMode;
        if (state.currentReport?.data) renderCharts(state.currentReport.data);
      };
    });

    document.querySelectorAll(".modal-close").forEach((btn) => {
      btn.onclick = () => $(btn.dataset.close).classList.add("hidden");
    });

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        Object.values(state.charts).forEach((c) => c && c.resize());
      }, 120);
    });

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        clearTimeout(state.autoSyncPollTimer);
        state.autoSyncPollTimer = setTimeout(pollAutoSyncStatus, 400);
      }
    });

    initWlAutocomplete();
    window.appSelectDate = (dateIso) => {
      if (dateIso) loadReport(dateIso).catch((e) => {
        console.error(e);
        toast("加载复盘失败：" + e.message);
      });
    };

    window.addEventListener("message", async (e) => {
      if (e.origin !== window.location.origin) return;
      const msg = e.data || {};
      if (msg.type === "set-theme" && msg.theme) {
        applyTheme(msg.theme);
      } else if (msg.type === "select-date" && msg.date) {
        loadReport(msg.date).catch((err) => {
          console.error(err);
          toast("加载复盘失败：" + err.message);
        });
      } else if (msg.type === "reload-note" && msg.date && msg.date === state.currentDate) {
        try {
          const res = await api(`/api/notes/${msg.date}`);
          $("noteEditor").value = res.content || "";
          $("noteStatus").textContent = "已同步盘中快照";
          toast("盘中复盘快照已同步到当前日记");
        } catch (_) {}
      } else if (msg.type === "reload-watchlist") {
        toast("盘中已更新自选股（已同步 watchlist.md）");
        if (!$("modalWatchlist").classList.contains("hidden")) {
          openWatchlistModal();
        }
      }
    });
  }

  async function init() {
    bindEvents();
    const params = new URLSearchParams(window.location.search);
    if (params.get("embedded") === "1") {
      document.querySelector(".brand-dot")?.classList.add("hidden");
      document.querySelector(".brand-title")?.classList.add("hidden");
      $("btnTheme")?.classList.add("hidden");
    }
    const reqDate = params.get("date");
    loadAiStatus();
    await loadDates(!reqDate);
    if (reqDate) await loadReport(reqDate);
    pollAutoSyncStatus();
  }

  init().catch((err) => {
    console.error(err);
    toast("初始化失败：" + err.message);
  });
})();
