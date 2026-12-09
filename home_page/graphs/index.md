---
title: Graphs
---

<div class="graph-actions">
  <a class="primary-link" href="{{ '/importgraph/' | relative_url }}">Open import graph</a>
  <a class="secondary-link" href="{{ '/performance/' | relative_url }}">View build performance</a>
</div>

This page describes TorchLean's module structure through its import graph: each Lean module and
the modules it imports directly. The [import graph]({{ '/importgraph/' | relative_url }}) draws the
four libraries `TorchLean.Tensor`, `TorchLean.CUDA`, `TorchLean.NN` and `TorchLean.Verify` from the
built modules. The explorer below covers every Lean file in the repository, including the examples,
the tests and the guide's chapters. Following the importers of a file from module to module shows
which modules a change to it can affect. Modules from other packages, such as FloatLib and
Mathlib, appear by name.

The explorer's data comes from `scripts/checks/dependency_audit.py`, which reads the import header
of each file without elaborating it. The same script, run by the lint step, checks that imports go
in one direction, `TorchLean.Tensor` < `TorchLean.CUDA` < `TorchLean.NN` < `TorchLean.Verify` <
`TorchLeanExamples` < `TorchLeanTest`: no module imports one from a later library.

<div class="dep-dashboard" id="dep-dashboard">
  <section class="dep-panel dep-summary graph-overview">
    <div>
      <h2>Import Graph</h2>
      <p class="dep-panel-intro">
        An edge is one direct <code>import</code> in a Lean file. Re-export edges are
        <code>public import</code>s. The longest chain counts edges between the repository's own
        modules and leaves out the test-suite and verification-CLI entry points.
      </p>
    </div>
    <div class="dep-stat-grid" id="dep-summary-cards">
      <div class="dep-loading">Loading import graph…</div>
    </div>
  </section>

  <section class="dep-panel">
    <h2>Source Snapshot</h2>
    <p class="dep-panel-intro">
      Counts over every Lean file in the repository, with comments and strings masked before
      declaration headers are matched. They indicate the size of the code base; they are not a
      count of proved results.
    </p>
    <div class="dep-stat-grid" id="dep-code-cards">
      <div class="dep-loading">Loading source statistics…</div>
    </div>
  </section>

  <section class="dep-panel">
    <h2>Module Explorer</h2>
    <div class="dep-controls">
      <label>
        Search module
        <input id="dep-search" type="search" placeholder="Tensor, IR, CROWN, FNO…" />
      </label>
      <label>
        Importing area
        <select id="dep-src-layer"></select>
      </label>
      <label>
        Imported area
        <select id="dep-dst-layer"></select>
      </label>
    </div>
    <div class="dep-mini-note">
      The area filters keep the modules of one area, such as <code>TorchLean.NN</code>, or the
      modules that import from one. Select a module to list its direct imports and the modules
      that import it directly, with the file and line of each <code>import</code>.
    </div>
    <div class="dep-two-col">
      <div>
        <h3>Matching Modules</h3>
        <div id="dep-module-list" class="dep-list"></div>
      </div>
      <div>
        <h3 id="dep-detail-title">Selected Module</h3>
        <div id="dep-module-detail" class="dep-detail muted">Select a module on the left.</div>
      </div>
    </div>
  </section>

</div>

<script>
(() => {
  const dataUrl = "{{ '/graphs/dependency-audit.json' | relative_url }}";
  const state = { report: null, selected: null };

  const $ = (id) => document.getElementById(id);
  const fmt = (n) => n == null ? "Unavailable" : Number(n).toLocaleString();
  const esc = (s) => String(s).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
  const layerOf = (mod) => {
    const parts = mod.split(".");
    if (parts[0] === "TorchLean" && parts.length >= 3) return `TorchLean.${parts[1]}`;
    return parts[0] || "unknown";
  };

  function setOptions(select, values, label) {
    select.innerHTML = [`<option value="">${label}</option>`]
      .concat(values.map(v => `<option value="${esc(v)}">${esc(v)}</option>`))
      .join("");
  }

  function renderSummary(report) {
    const s = report.summary;
    $("dep-summary-cards").innerHTML = [
      ["Modules", fmt(s.modules)],
      ["Import edges", fmt(s.import_edges)],
      ["Re-export edges", fmt(s.public_import_edges)],
      ["Longest chain", fmt(s.critical_path_import_edges)],
    ].map(([k, v]) => `
      <div class="dep-stat-card">
        <div class="dep-stat-value">${esc(v)}</div>
        <div class="dep-stat-label">${esc(k)}</div>
      </div>
    `).join("");
  }

  function renderCodeStats(report) {
    const stats = report.code_stats;
    if (!stats) {
      $("dep-code-cards").innerHTML = `<div class="dep-error">No source statistics found.</div>`;
      return;
    }
    $("dep-code-cards").innerHTML = [
      ["Lean files", fmt(stats.lean_files)],
      ["Lean source lines", fmt(stats.total_lines)],
      ["Code lines", fmt(stats.code_lines)],
      ["Declaration headers", fmt(stats.declarations)],
      ["Theorem/lemma headers", fmt(stats.theorem_like_declarations)],
      ["Comment/blank lines", fmt(stats.blank_or_comment_lines)],
    ].map(([k, v]) => `
      <div class="dep-stat-card">
        <div class="dep-stat-value">${esc(v)}</div>
        <div class="dep-stat-label">${esc(k)}</div>
      </div>
    `).join("");

  }

  function buildIndex(report) {
    // The namespace table includes source modules with no import edges.
    const modules = new Set(Object.keys(report.namespaces || {}));
    for (const edge of report.edges) {
      modules.add(edge.src);
      modules.add(edge.dst);
    }
    const imports = new Map();
    const importers = new Map();
    for (const mod of modules) {
      imports.set(mod, []);
      importers.set(mod, []);
    }
    for (const edge of report.edges) {
      imports.get(edge.src)?.push(edge);
      importers.get(edge.dst)?.push(edge);
    }
    return { modules: [...modules].sort(), imports, importers };
  }

  function renderModuleList() {
    const report = state.report;
    const idx = report._index;
    const query = $("dep-search").value.trim().toLowerCase();
    const srcLayer = $("dep-src-layer").value;
    const dstLayer = $("dep-dst-layer").value;
    const imports = idx.imports;

    let mods = idx.modules.filter(mod => {
      if (query && !mod.toLowerCase().includes(query)) return false;
      if (srcLayer && layerOf(mod) !== srcLayer) return false;
      if (dstLayer) {
        const out = imports.get(mod) || [];
        if (!out.some(edge => layerOf(edge.dst) === dstLayer)) return false;
      }
      return true;
    });
    const matchCount = mods.length;
    mods = mods.slice(0, 180);

    $("dep-module-list").innerHTML =
      (matchCount > mods.length ? `<p class="muted">Showing ${mods.length} of ${matchCount} matches. Narrow the filters to see more.</p>` : "") + mods.map(mod => {
      const out = idx.imports.get(mod)?.length || 0;
      const inc = idx.importers.get(mod)?.length || 0;
      const active = mod === state.selected ? " active" : "";
      return `
        <button class="dep-module${active}" type="button" data-module="${esc(mod)}">
          <span>${esc(mod)}</span>
          <small>${esc(layerOf(mod))} · imports ${out} · imported by ${inc}</small>
        </button>
      `;
    }).join("") || `<div class="muted">No modules match the current filter.</div>`;

    $("dep-module-list").querySelectorAll("button[data-module]").forEach(btn => {
      btn.addEventListener("click", () => {
        state.selected = btn.dataset.module;
        renderModuleList();
        renderDetail();
      });
    });
  }

  function edgeList(title, edges, side) {
    if (!edges.length) return `<h4>${title}</h4><div class="muted">None.</div>`;
    return `
      <h4>${title}${edges.length > 80 ? ` (first 80 of ${edges.length})` : ""}</h4>
      <ul class="dep-edge-list">
        ${edges.slice(0, 80).map(e => {
          const mod = side === "dst" ? e.dst : e.src;
          return `<li><button type="button" data-module="${esc(mod)}">${esc(mod)}</button>
            <small>${e.public ? "re-exported" : "local"} · ${esc(e.path)}:${e.line}</small></li>`;
        }).join("")}
      </ul>
    `;
  }

  function renderDetail() {
    const mod = state.selected;
    if (!mod) {
      $("dep-detail-title").textContent = "Selected Module";
      $("dep-module-detail").innerHTML = "Select a module on the left.";
      $("dep-module-detail").classList.add("muted");
      return;
    }
    $("dep-module-detail").classList.remove("muted");
    const idx = state.report._index;
    const out = (idx.imports.get(mod) || []).sort((a, b) => a.dst.localeCompare(b.dst));
    const inc = (idx.importers.get(mod) || []).sort((a, b) => a.src.localeCompare(b.src));
    $("dep-detail-title").textContent = mod;
    $("dep-module-detail").innerHTML = `
      <div class="dep-module-meta">
        <span>${esc(layerOf(mod))}</span>
        <span>${out.length} imports</span>
        <span>${inc.length} importers</span>
      </div>
      ${edgeList("Imports", out, "dst")}
      ${edgeList("Imported By", inc, "src")}
    `;
    $("dep-module-detail").querySelectorAll("button[data-module]").forEach(btn => {
      btn.addEventListener("click", () => {
        state.selected = btn.dataset.module;
        $("dep-search").value = state.selected;
        renderModuleList();
        renderDetail();
      });
    });
  }

  fetch(dataUrl)
    .then(resp => {
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      return resp.json();
    })
    .then(report => {
      state.report = report;
      report._index = buildIndex(report);
      const layers = [...new Set(report._index.modules.map(layerOf))].sort();
      setOptions($("dep-src-layer"), layers, "All importing areas");
      setOptions($("dep-dst-layer"), layers, "Any imported area");
      renderSummary(report);
      renderCodeStats(report);
      $("dep-search").addEventListener("input", renderModuleList);
      $("dep-src-layer").addEventListener("change", renderModuleList);
      $("dep-dst-layer").addEventListener("change", renderModuleList);
      renderModuleList();
    })
    .catch(err => {
      $("dep-summary-cards").innerHTML =
        `<div class="dep-error">Could not load the import graph: ${esc(err.message)}</div>`;
      $("dep-code-cards").innerHTML =
        `<div class="dep-error">Could not load codebase statistics.</div>`;
    });
})();
</script>
