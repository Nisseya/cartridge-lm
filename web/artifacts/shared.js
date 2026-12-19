/* rsilab Editorial Artifacts — Masthead, Theme, Formatting & Interactive Tufte SVG Charts */
(function () {
  const CHAPTERS = [
    { id: "live", href: "live_monitor.html", label: "● Live" },
    { id: "anatomy", href: "ladder_anatomy.html", label: "Anatomie" },
    { id: "index", href: "index.html", label: "00 Synthèse" },
    { id: "t1", href: "track1_looped.html", label: "01 Looped" },
    { id: "t2", href: "track2_pkm.html", label: "02 PKM" },
    { id: "t3", href: "track3_patching.html", label: "03 Patching" },
    { id: "t4", href: "track4_ttt.html", label: "04 TTT" },
    { id: "t5", href: "track5_bitnet.html", label: "05 1.58-bit" },
    { id: "t6", href: "track6_diffusion.html", label: "06 Diffusion" },
    { id: "t7", href: "track7_speculative.html", label: "07 Chirurgie" },
  ];

  // Restrained editorial ink palette (no neon / pastel slop)
  const INKS = {
    vermilion: "#b8432b",
    slate: "#2f5478",
    forest: "#256445",
    ochre: "#9a6318",
    plum: "#6b3f69",
    charcoal: "#161614",
    stone: "#8a857b",
  };
  const SERIES_COLORS = [
    INKS.vermilion,
    INKS.slate,
    INKS.forest,
    INKS.ochre,
    INKS.plum,
    INKS.stone,
  ];

  function setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("rsilab_ed_theme", theme);
    const btn = document.getElementById("themeBtn");
    if (btn) btn.textContent = theme === "dark" ? "Clair" : "Sombre";
  }

  function initPage(activeId) {
    const saved = localStorage.getItem("rsilab_ed_theme") || "light";
    setTheme(saved);
    const nav = document.createElement("header");
    nav.className = "masthead";
    nav.innerHTML = `
      <div class="masthead-inner">
        <a class="wordmark" href="index.html">rsilab <span>Notes de recherche</span></a>
        <nav class="chapters">
          ${CHAPTERS.map(
            (c) => `<a href="${c.href}" class="${c.id === activeId ? "active" : ""}">${c.label}</a>`
          ).join("")}
        </nav>
        <button id="themeBtn" class="theme-toggle" type="button">${saved === "dark" ? "Clair" : "Sombre"}</button>
      </div>
    `;
    document.body.prepend(nav);
    document.getElementById("themeBtn").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "light";
      setTheme(cur === "dark" ? "light" : "dark");
    });
  }

  function fmtNum(v, d = 2) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Number(v).toFixed(d);
  }
  function fmtInt(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Math.round(v).toLocaleString("fr-FR");
  }
  function fmtSI(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    const a = Math.abs(v);
    if (a >= 1e15) return (v / 1e15).toFixed(2) + " P";
    if (a >= 1e12) return (v / 1e12).toFixed(2) + " T";
    if (a >= 1e9) return (v / 1e9).toFixed(2) + " G";
    if (a >= 1e6) return (v / 1e6).toFixed(2) + " M";
    if (a >= 1e3) return (v / 1e3).toFixed(1) + " k";
    return v.toFixed(2);
  }

  /**
   * Tufte-style interactive SVG line chart with live vertical crosshair & hover tooltip.
   */
  function renderLineChart(selector, series, opts = {}) {
    const host = typeof selector === "string" ? document.querySelector(selector) : selector;
    if (!host) return;
    const valid = series.filter((s) => s.points && s.points.length > 0);
    if (!valid.length) {
      host.innerHTML = `<p style="color:var(--muted);font-family:var(--mono);font-size:0.8rem">En attente des données de benchmark…</p>`;
      return;
    }

    const W = opts.width || 820;
    const H = opts.height || 310;
    const pad = { top: 18, right: 24, bottom: 44, left: 62 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    for (const s of valid) {
      for (const p of s.points) {
        if (p.x < xMin) xMin = p.x;
        if (p.x > xMax) xMax = p.x;
        if (p.y < yMin) yMin = p.y;
        if (p.y > yMax) yMax = p.y;
      }
    }
    if (opts.yMin !== undefined) yMin = opts.yMin;
    if (opts.yMax !== undefined) yMax = opts.yMax;
    if (xMin === xMax) { xMin -= 1; xMax += 1; }
    if (yMin === yMax) { yMin -= 0.5; yMax += 0.5; }
    const yp = (yMax - yMin) * 0.08;
    if (opts.yMin === undefined) yMin -= yp;
    if (opts.yMax === undefined) yMax += yp;

    const sx = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * pw;
    const sy = (y) => pad.top + ph - ((y - yMin) / (yMax - yMin)) * ph;
    const xFmt = opts.xFormat || fmtSI;
    const yFmt = opts.yFormat || ((v) => v.toFixed(2));

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const val = yMin + (i / 4) * (yMax - yMin);
      const y = sy(val);
      grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="var(--rule)" stroke-width="1"/>`;
      grid += `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" fill="var(--muted)" font-size="11" font-family="var(--mono)">${yFmt(val)}</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const val = xMin + (i / 4) * (xMax - xMin);
      const x = sx(val);
      grid += `<line x1="${x}" y1="${pad.top + ph}" x2="${x}" y2="${pad.top + ph + 5}" stroke="var(--rule-strong)"/>`;
      grid += `<text x="${x}" y="${H - 18}" text-anchor="middle" fill="var(--muted)" font-size="11" font-family="var(--mono)">${xFmt(val)}</text>`;
    }

    let paths = "";
    valid.forEach((s, idx) => {
      const col = s.color || SERIES_COLORS[idx % SERIES_COLORS.length];
      const d = s.points
        .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
        .join(" ");
      const dash = s.dashed ? `stroke-dasharray="5,4"` : "";
      const sw = s.dashed ? 1.8 : 2.4;
      paths += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${sw}" ${dash} stroke-linejoin="round" stroke-linecap="round"/>`;
      const last = s.points[s.points.length - 1];
      paths += `<circle cx="${sx(last.x).toFixed(1)}" cy="${sy(last.y).toFixed(1)}" r="3.5" fill="${col}"/>`;
    });

    const xLbl = opts.xLabel
      ? `<text x="${pad.left + pw / 2}" y="${H - 2}" text-anchor="middle" fill="var(--muted)" font-size="11" font-family="var(--mono)">${opts.xLabel}</text>`
      : "";
    const yLbl = opts.yLabel
      ? `<text x="14" y="${pad.top + ph / 2}" text-anchor="middle" fill="var(--muted)" font-size="11" font-family="var(--mono)" transform="rotate(-90 14 ${pad.top + ph / 2})">${opts.yLabel}</text>`
      : "";

    const legend = valid
      .map((s, idx) => {
        const col = s.color || SERIES_COLORS[idx % SERIES_COLORS.length];
        const border = s.dashed ? `border-top:2px dashed ${col};height:0` : `background:${col}`;
        return `<span class="legend-entry"><span class="legend-line" style="${border}"></span>${s.label}</span>`;
      })
      .join("");

    host.innerHTML = `
      <div class="chart-wrap">
        <svg class="chart-svg" viewBox="0 0 ${W} ${H}">
          ${grid}
          <line x1="${pad.left}" y1="${pad.top + ph}" x2="${W - pad.right}" y2="${pad.top + ph}" stroke="var(--ink)" stroke-width="1"/>
          ${paths}
          <line class="crosshair" x1="0" y1="${pad.top}" x2="0" y2="${pad.top + ph}" stroke="var(--muted)" stroke-dasharray="2,3" opacity="0"/>
          ${xLbl}
          ${yLbl}
          <rect class="hit" x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="transparent" style="cursor:crosshair"/>
        </svg>
        <div class="chart-tip"></div>
        <div class="legend-bar">${legend}</div>
      </div>
    `;

    const svg = host.querySelector("svg");
    const hit = host.querySelector(".hit");
    const cross = host.querySelector(".crosshair");
    const tip = host.querySelector(".chart-tip");

    hit.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const mx = ((ev.clientX - rect.left) / rect.width) * W;
      const xVal = xMin + ((mx - pad.left) / pw) * (xMax - xMin);
      cross.setAttribute("x1", mx);
      cross.setAttribute("x2", mx);
      cross.setAttribute("opacity", "0.75");

      const lines = [`<div style="opacity:0.7;margin-bottom:3px">${opts.xLabel || "x"} ≈ ${xFmt(xVal)}</div>`];
      valid.forEach((s, idx) => {
        const col = s.color || SERIES_COLORS[idx % SERIES_COLORS.length];
        let best = s.points[0], bestD = Infinity;
        for (const p of s.points) {
          const dist = Math.abs(p.x - xVal);
          if (dist < bestD) { bestD = dist; best = p; }
        }
        lines.push(`<div><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${col};margin-right:6px"></span>${s.label}: <strong>${yFmt(best.y)}</strong></div>`);
      });
      tip.innerHTML = lines.join("");
      tip.style.opacity = "1";
      const leftPx = ev.clientX - rect.left + 14;
      const clampedLeft = leftPx + tip.offsetWidth > rect.width ? leftPx - tip.offsetWidth - 28 : leftPx;
      tip.style.left = Math.max(4, clampedLeft) + "px";
      tip.style.top = Math.max(4, ev.clientY - rect.top - 24) + "px";
    });
    hit.addEventListener("mouseleave", () => {
      cross.setAttribute("opacity", "0");
      tip.style.opacity = "0";
    });
  }

  function renderBars(selector, items, opts = {}) {
    const host = typeof selector === "string" ? document.querySelector(selector) : selector;
    if (!host || !items.length) return;
    const maxV = opts.maxVal || Math.max(...items.map((i) => i.value), 1e-6);
    host.innerHTML = items
      .map((it, idx) => {
        const pct = Math.max(1.5, Math.min(100, (it.value / maxV) * 100));
        const col = it.color || SERIES_COLORS[idx % SERIES_COLORS.length];
        return `
          <div style="margin:11px 0">
            <div style="display:flex;justify-content:space-between;font-size:0.84rem;margin-bottom:4px">
              <span style="color:var(--ink)">${it.label}</span>
              <span style="font-family:var(--mono);color:var(--ink-2)">${it.display || fmtNum(it.value)}</span>
            </div>
            <div style="height:7px;background:var(--inset);border-radius:2px;overflow:hidden">
              <div style="height:100%;width:${pct.toFixed(1)}%;background:${col};transition:width 0.3s ease"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  window.EdUI = {
    INKS,
    SERIES_COLORS,
    initPage,
    fmtNum,
    fmtInt,
    fmtSI,
    renderLineChart,
    renderBars,
  };
})();
