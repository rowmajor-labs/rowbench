/* Row Major — zero-dependency UI interactions */
(function () {
  "use strict";

  const DATA = window.ROWBENCH_DATA || null;

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatErr(val) {
    if (val === null || val === undefined) return "—";
    if (val < 0.0001) return val.toExponential(2);
    return val.toFixed(5);
  }

  /* ------------------------------------------------------------------
     1. Mobile Navigation Drawer
  ------------------------------------------------------------------ */
  function initMobileNav() {
    const toggle = document.querySelector(".menu-toggle");
    const drawer = document.getElementById("mobile-drawer");
    const header = document.querySelector(".site-header");
    if (!toggle || !drawer) return;

    function syncDrawerTop() {
      if (!header) return;
      const rect = header.getBoundingClientRect();
      drawer.style.top = Math.max(0, Math.round(rect.bottom)) + "px";
    }

    function setOpen(open) {
      if (open) {
        syncDrawerTop();
      }
      drawer.classList.toggle("open", open);
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
      drawer.setAttribute("aria-hidden", open ? "false" : "true");
    }

    toggle.addEventListener("click", function () {
      const isOpen = drawer.classList.contains("open");
      setOpen(!isOpen);
    });

    drawer.querySelectorAll("a").forEach(function (link) {
      link.addEventListener("click", function () {
        setOpen(false);
      });
    });

    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && drawer.classList.contains("open")) {
        setOpen(false);
        toggle.focus();
      }
    });

    window.addEventListener("scroll", function () {
      if (drawer.classList.contains("open")) {
        syncDrawerTop();
      }
    }, { passive: true });

    window.addEventListener("resize", function () {
      if (window.innerWidth > 900 && drawer.classList.contains("open")) {
        setOpen(false);
      } else if (drawer.classList.contains("open")) {
        syncDrawerTop();
      }
    });
  }

  /* ------------------------------------------------------------------
     2. Hero Roofline Telemetry Panel (index.html)
  ------------------------------------------------------------------ */
  function initHeroTelemetry() {
    const listEl = document.getElementById("telemetry-rows");
    const footEl = document.getElementById("telemetry-foot");
    if (!listEl || !footEl || !DATA) return;

    const MAX_PCT = 135;
    let activeKey = "decode_attention";

    function render() {
      listEl.innerHTML = DATA.order
        .map(function (key) {
          const t = DATA.tasks[key];
          const left = (t.pct_min / MAX_PCT) * 100;
          const width = Math.max(((t.pct_max - t.pct_min) / MAX_PCT) * 100, 1.4);
          const gapLeft = (t.pct_max / MAX_PCT) * 100;
          const gapWidth = Math.max(((100 - t.pct_max) / MAX_PCT) * 100, 0);
          const isActive = key === activeKey;
          const cls = t.high_headroom ? "headroom" : "";
          const gapHtml = t.high_headroom
            ? `<span class="telemetry-gap" style="left:${gapLeft.toFixed(2)}%;width:${gapWidth.toFixed(2)}%"></span>`
            : "";

          return `
            <button type="button" class="telemetry-row${isActive ? " active" : ""}" data-task="${key}" aria-pressed="${isActive}">
              <span class="telemetry-name">${escapeHtml(t.name)}</span>
              <span class="telemetry-track" aria-hidden="true">
                ${gapHtml}
                <span class="telemetry-bar ${cls}" style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%"></span>
              </span>
              <span class="telemetry-val${t.high_headroom ? " accent" : ""}">${escapeHtml(t.pct_range)}</span>
            </button>
          `;
        })
        .join("");

      const active = DATA.tasks[activeKey];
      footEl.innerHTML = `
        <div>
          <div class="t-detail-label">Strong Baseline</div>
          <div class="t-detail-val">${escapeHtml(active.baseline_label)}</div>
        </div>
        <div>
          <div class="t-detail-label">Bandwidth / Headroom</div>
          <div class="t-detail-val">${escapeHtml(active.bw_range)} · ${escapeHtml(active.headroom)}</div>
        </div>
        <div>
          <div class="t-detail-label">Tightest Shape</div>
          <div class="t-detail-val mono">${escapeHtml(active.worst_shape)}</div>
        </div>
        <div>
          <div class="t-detail-label">Shape Sweep</div>
          <div class="t-detail-val">${active.rows.length} shapes · ${escapeHtml(active.category)}</div>
        </div>
      `;

      listEl.querySelectorAll(".telemetry-row").forEach(function (btn) {
        btn.addEventListener("click", function () {
          activeKey = btn.getAttribute("data-task");
          render();
        });
      });
    }

    render();
  }

  /* ------------------------------------------------------------------
     3. Interactive RowBench Kernel Explorer (index.html)
  ------------------------------------------------------------------ */
  function initKernelExplorer() {
    const tabsEl = document.getElementById("explorer-tabs");
    const metaEl = document.getElementById("explorer-meta");
    const bodyEl = document.getElementById("explorer-tbody");
    const footNoteEl = document.getElementById("explorer-note");
    if (!tabsEl || !metaEl || !bodyEl || !DATA) return;

    let activeKey = "decode_attention";

    function renderTabs() {
      tabsEl.innerHTML = DATA.order
        .map(function (key) {
          const t = DATA.tasks[key];
          const isActive = key === activeKey;
          return `
            <button type="button" class="kernel-tab${isActive ? " active" : ""}" role="tab" aria-selected="${isActive}" data-kernel="${key}">
              <span class="kernel-tab-name">${escapeHtml(t.name)}</span>
              <span class="kernel-tab-meta${t.high_headroom ? " hot" : ""}">${escapeHtml(t.pct_range)}</span>
            </button>
          `;
        })
        .join("");

      tabsEl.querySelectorAll(".kernel-tab").forEach(function (btn) {
        btn.addEventListener("click", function () {
          activeKey = btn.getAttribute("data-kernel");
          render();
        });
      });
    }

    function render() {
      renderTabs();
      const t = DATA.tasks[activeKey];
      const badgeClass = t.high_headroom ? "badge badge-accent" : "badge";

      metaEl.innerHTML = `
        <div class="explorer-meta-left">
          <div class="h3 mono" style="margin:0;font-size:16px">${escapeHtml(t.name)}</div>
          <p class="explorer-desc">${escapeHtml(t.description)}</p>
          <div class="explorer-baseline">Baseline: ${escapeHtml(t.baseline_label)} · Calibration geomean: ${t.speedup_geomean.toFixed(4)}×</div>
        </div>
        <div class="explorer-badges">
          <span class="${badgeClass}">${escapeHtml(t.high_headroom ? t.headroom + " headroom" : t.headroom)}</span>
          <span class="badge">${escapeHtml(t.category)}</span>
          <span class="badge badge-pass">${t.rows.length}/${t.rows.length} PASS</span>
        </div>
      `;

      bodyEl.innerHTML = t.rows
        .map(function (r) {
          const fillW = Math.min((r.pct_of_copy_bw / 135) * 100, 100);
          return `
            <tr>
              <td class="cell-shape">${escapeHtml(r.shape)}</td>
              <td class="num cell-mono">${r.baseline_ms.toFixed(3)} ms</td>
              <td class="num cell-mono">${r.bandwidth_gbs.toFixed(1)} GB/s</td>
              <td class="cell-bar">
                <div class="mini-bar-wrap">
                  <div class="mini-track" aria-hidden="true">
                    <div class="mini-fill${t.high_headroom ? " hot" : ""}" style="width:${fillW.toFixed(1)}%"></div>
                  </div>
                  <span class="cell-mono" style="min-width:48px;text-align:right;color:${t.high_headroom ? "var(--accent)" : "var(--ink)"}">${r.pct_of_copy_bw.toFixed(1)}%</span>
                </div>
              </td>
              <td class="num cell-mono">${formatErr(r.max_abs_err)}</td>
              <td class="num"><span class="badge badge-pass">${r.correct ? "PASS" : "FAIL"}</span></td>
            </tr>
          `;
        })
        .join("");

      if (footNoteEl) {
        footNoteEl.textContent = t.note;
      }
    }

    render();
  }

  /* ------------------------------------------------------------------
     4. Full 28-Shape Matrix (benchmarks.html)
  ------------------------------------------------------------------ */
  function initBenchmarkMatrix() {
    const tbody = document.getElementById("matrix-tbody");
    const filterContainer = document.getElementById("matrix-filters");
    const sortSelect = document.getElementById("matrix-sort");
    const countEl = document.getElementById("matrix-count");
    if (!tbody || !filterContainer || !DATA) return;

    const allRows = [];
    DATA.order.forEach(function (key) {
      const t = DATA.tasks[key];
      t.rows.forEach(function (r) {
        allRows.push({
          kernel: t.name,
          category: t.category,
          baseline_label: t.baseline_label,
          high_headroom: t.high_headroom,
          shape: r.shape,
          baseline_ms: r.baseline_ms,
          bandwidth_gbs: r.bandwidth_gbs,
          pct_of_copy_bw: r.pct_of_copy_bw,
          tflops: r.tflops,
          max_abs_err: r.max_abs_err,
          correct: r.correct
        });
      });
    });

    let activeFilter = "all";
    let activeSort = "default";

    function getFiltered() {
      const filtered = allRows.filter(function (row) {
        if (activeFilter === "all") return true;
        if (activeFilter === "high") return row.high_headroom;
        return row.category.toLowerCase() === activeFilter;
      });

      if (activeSort === "pct-asc") {
        filtered.sort(function (a, b) { return a.pct_of_copy_bw - b.pct_of_copy_bw; });
      } else if (activeSort === "bw-desc") {
        filtered.sort(function (a, b) { return b.bandwidth_gbs - a.bandwidth_gbs; });
      } else if (activeSort === "ms-desc") {
        filtered.sort(function (a, b) { return b.baseline_ms - a.baseline_ms; });
      }
      return filtered;
    }

    function render() {
      const rows = getFiltered();
      if (countEl) {
        countEl.textContent = "Showing " + rows.length + " of " + allRows.length + " shapes";
      }

      tbody.innerHTML = rows
        .map(function (r) {
          const fillW = Math.min((r.pct_of_copy_bw / 135) * 100, 100);
          return `
            <tr>
              <td class="cell-mono" style="color:var(--ink);font-weight:500">${escapeHtml(r.kernel)}</td>
              <td class="cell-shape">${escapeHtml(r.shape)}</td>
              <td style="font-size:12px;color:var(--ink-muted)">${escapeHtml(r.baseline_label)}</td>
              <td class="num cell-mono">${r.baseline_ms.toFixed(3)}</td>
              <td class="num cell-mono">${r.bandwidth_gbs.toFixed(1)}</td>
              <td class="cell-bar">
                <div class="mini-bar-wrap">
                  <div class="mini-track" aria-hidden="true">
                    <div class="mini-fill${r.high_headroom ? " hot" : ""}" style="width:${fillW.toFixed(1)}%"></div>
                  </div>
                  <span class="cell-mono" style="min-width:48px;text-align:right;color:${r.high_headroom ? "var(--accent)" : "var(--ink)"}">${r.pct_of_copy_bw.toFixed(1)}%</span>
                </div>
              </td>
              <td class="num cell-mono">${r.tflops !== null ? r.tflops.toFixed(3) : "—"}</td>
              <td class="num"><span class="badge badge-pass">${r.correct ? "PASS" : "FAIL"}</span></td>
            </tr>
          `;
        })
        .join("");
    }

    filterContainer.querySelectorAll(".filter-pill").forEach(function (pill) {
      pill.addEventListener("click", function () {
        filterContainer.querySelectorAll(".filter-pill").forEach(function (p) {
          p.classList.remove("active");
          p.setAttribute("aria-pressed", "false");
        });
        pill.classList.add("active");
        pill.setAttribute("aria-pressed", "true");
        activeFilter = pill.getAttribute("data-filter");
        render();
      });
    });

    if (sortSelect) {
      sortSelect.addEventListener("change", function () {
        activeSort = sortSelect.value;
        render();
      });
    }

    render();
  }

  /* ------------------------------------------------------------------
     5. Code Module Tabs & Copy-to-Clipboard
  ------------------------------------------------------------------ */
  function initCodeModules() {
    document.querySelectorAll("[data-code-module]").forEach(function (mod) {
      const tabs = mod.querySelectorAll(".code-tab");
      const panes = mod.querySelectorAll(".code-pane");
      if (!tabs.length) return;

      tabs.forEach(function (tab) {
        tab.addEventListener("click", function () {
          const target = tab.getAttribute("data-tab");
          tabs.forEach(function (t) {
            const active = t === tab;
            t.classList.toggle("active", active);
            t.setAttribute("aria-selected", active ? "true" : "false");
          });
          panes.forEach(function (p) {
            p.classList.toggle("active", p.getAttribute("data-pane") === target);
          });
        });
      });
    });

    document.querySelectorAll("[data-copy-btn]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const module = btn.closest(".code-module");
        if (!module) return;
        const activePane = module.querySelector(".code-pane.active") || module.querySelector(".code-pane");
        if (!activePane) return;

        const text = activePane.textContent.replace(/^\n+|\n+$/g, "");
        function markCopied() {
          const orig = btn.textContent;
          btn.textContent = "Copied";
          btn.classList.add("copied");
          setTimeout(function () {
            btn.textContent = orig;
            btn.classList.remove("copied");
          }, 1600);
        }

        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(markCopied).catch(fallbackCopy);
        } else {
          fallbackCopy();
        }

        function fallbackCopy() {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          try {
            document.execCommand("copy");
            markCopied();
          } catch (err) {
            /* silent */
          }
          document.body.removeChild(ta);
        }
      });
    });
  }

  /* ------------------------------------------------------------------
     6. Research Paper TOC Scroll-Spy (research.html)
  ------------------------------------------------------------------ */
  function initTocScrollSpy() {
    const tocLinks = Array.from(document.querySelectorAll(".paper-toc ol a"));
    if (!tocLinks.length) return;

    const sections = tocLinks
      .map(function (a) {
        const id = a.getAttribute("href");
        return id && id.startsWith("#") ? document.querySelector(id) : null;
      })
      .filter(Boolean);

    if (!sections.length) return;

    function update() {
      const scrollPos = window.scrollY + 130;
      let current = sections[0].id;
      for (let i = 0; i < sections.length; i++) {
        if (sections[i].offsetTop <= scrollPos) {
          current = sections[i].id;
        }
      }
      tocLinks.forEach(function (link) {
        link.classList.toggle("active", link.getAttribute("href") === "#" + current);
      });
    }

    window.addEventListener("scroll", update, { passive: true });
    update();
  }

  /* Boot */
  initMobileNav();
  initHeroTelemetry();
  initKernelExplorer();
  initBenchmarkMatrix();
  initCodeModules();
  initTocScrollSpy();
})();
