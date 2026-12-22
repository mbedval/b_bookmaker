(() => {
  const LANG_LABELS = {
    eng: "English",
    hin: "Hindi",
    san: "Sanskrit",
    san_iast: "Sanskrit (IAST)",
  };

  const state = {
    selectedFile: null,
    docId: null,
    analysis: null,
    selectedLangs: new Set(["eng"]),
    activeJobId: null,
    eventSource: null,
    lastEndPage: 0,
  };

  const el = (id) => document.getElementById(id);

  function showBanner(msg, type = "error") {
    const b = el("banner");
    if (!msg) {
      b.classList.add("hidden");
      return;
    }
    b.className = `banner ${type}`;
    b.textContent = msg;
  }

  function setStep(stepNum) {
    [1, 2, 3, 4].forEach((n) => {
      el(`step-${n}`).classList.toggle("hidden", n !== stepNum);
    });
    document.querySelectorAll(".stepper .step").forEach((node) => {
      const n = Number(node.dataset.step);
      node.classList.toggle("active", n === stepNum);
      node.classList.toggle("done", n < stepNum);
    });
  }

  function formatDuration(sec) {
    if (sec === null || sec === undefined || Number.isNaN(sec)) return "—";
    if (sec < 60) return `${sec.toFixed(1)}s`;
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return `${m}m ${s}s`;
  }

  function formatSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  async function loadSystemStatus() {
    try {
      const res = await fetch("/api/system");
      const data = await res.json();
      const pill = el("engine-status-pill");
      if (data.any_ocr_available) {
        const active = data.recommended_backend;
        const langs = data.backends[active]?.installed_languages || [];
        pill.className = "status-pill ready";
        pill.textContent = `OCR Ready · ${active} (${langs.length} lang${langs.length === 1 ? "" : "s"})`;
        el("setup-card").classList.add("hidden");
      } else {
        pill.className = "status-pill warn";
        pill.textContent = "Direct Text Ready · OCR Not Installed";
        el("setup-card").classList.remove("hidden");
        el("setup-details").textContent = data.backends?.tesseract?.setup_hint || "";
      }
    } catch {
      el("engine-status-pill").textContent = "Status unavailable";
    }
  }

  // Step 1: Dropzone / File selection
  const dropzone = el("dropzone");
  const fileInput = el("file-input");

  el("browse-btn").addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) chooseFile(file);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files[0]) chooseFile(fileInput.files[0]);
  });

  function chooseFile(file) {
    state.selectedFile = file;
    el("selected-file-label").textContent = `Selected: ${file.name} (${formatSize(file.size)})`;
    el("local-path-input").value = "";
    showBanner("");
  }

  // Analyze PDF
  el("analyze-btn").addEventListener("click", async () => {
    showBanner("");
    const localPath = el("local-path-input").value.trim();
    if (!state.selectedFile && !localPath) {
      showBanner("Please select a PDF file or enter a local file path.", "error");
      return;
    }

    const btn = el("analyze-btn");
    btn.disabled = true;
    btn.querySelector(".btn-label").textContent = "Analyzing PDF…";

    try {
      const fd = new FormData();
      if (state.selectedFile) {
        fd.append("file", state.selectedFile);
      } else {
        fd.append("local_path", localPath);
      }
      fd.append("probe_ocr", el("probe-ocr-check").checked ? "true" : "false");

      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Analysis failed.");

      state.docId = data.doc_id;
      state.analysis = data.analysis;
      populateStep2(data.analysis, data.suggested_output_name);
      setStep(2);
    } catch (err) {
      showBanner(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.querySelector(".btn-label").textContent = "Analyze PDF";
    }
  });

  function syncLangChips() {
    document.querySelectorAll(".lang-chip").forEach((btn) => {
      btn.classList.toggle("selected", state.selectedLangs.has(btn.dataset.lang));
    });
  }

  document.querySelectorAll(".lang-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = btn.dataset.lang;
      if (state.selectedLangs.has(code)) {
        if (state.selectedLangs.size > 1) state.selectedLangs.delete(code);
      } else {
        state.selectedLangs.add(code);
      }
      syncLangChips();
    });
  });

  function updateRangeSummary() {
    if (!state.analysis) return;
    const total = state.analysis.total_pages;
    const s = Math.max(1, Number(el("start-page").value) || 1);
    const e = Math.min(total, Math.max(s, Number(el("end-page").value) || total));
    const count = e - s + 1;
    el("range-count-label").textContent = `${count} page${count === 1 ? "" : "s"} selected (of ${total})`;
  }

  el("start-page").addEventListener("input", updateRangeSummary);
  el("end-page").addEventListener("input", updateRangeSummary);

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.analysis) return;
      const total = state.analysis.total_pages;
      const preset = btn.dataset.preset;
      el("start-page").value = 1;
      el("end-page").value = preset === "all" ? total : Math.min(total, Number(preset));
      updateRangeSummary();
    });
  });

  function populateStep2(analysis, suggestedName) {
    el("analysis-filename").textContent = `${analysis.file_name} · ${formatSize(analysis.file_size_bytes)} · sampled pages: ${analysis.sampled_pages.join(", ")}`;
    const badge = el("badge-doctype");
    badge.className = `badge ${analysis.doc_type}`;
    badge.textContent = analysis.doc_type.toUpperCase();

    el("metric-pages").textContent = analysis.total_pages;
    el("metric-lang").textContent = analysis.detected_languages.map((c) => LANG_LABELS[c] || c).join(" + ");
    el("metric-conf").textContent = `${Math.round(analysis.language_confidence * 100)}%${analysis.ocr_probe_used ? " (OCR probe)" : ""}`;
    el("rationale-text").textContent = analysis.language_rationale;
    el("sample-snippet").textContent = analysis.sample_snippet || "(No readable text found in sampled pages — OCR will be used.)";

    const warnBox = el("analysis-warnings");
    if (analysis.warnings && analysis.warnings.length) {
      warnBox.innerHTML = analysis.warnings.map((w) => `<div>⚠ ${escapeHtml(w)}</div>`).join("");
      warnBox.classList.remove("hidden");
    } else {
      warnBox.classList.add("hidden");
    }

    state.selectedLangs = new Set(analysis.detected_languages.length ? analysis.detected_languages : ["eng"]);
    syncLangChips();

    el("start-page").max = analysis.total_pages;
    el("end-page").max = analysis.total_pages;
    el("start-page").value = 1;
    el("end-page").value = analysis.total_pages;
    updateRangeSummary();

    el("mode-select").value = analysis.recommended_mode;
    el("output-name").value = suggestedName || "book_draft.txt";

    const tbody = el("sample-table-body");
    tbody.innerHTML = (analysis.page_samples || [])
      .map(
        (p) => `
        <tr>
          <td>${p.page_number}</td>
          <td>${p.char_count}</td>
          <td>${Math.round(p.image_coverage * 100)}%</td>
          <td>${p.has_direct_text ? "Direct" : "OCR"}</td>
          <td>${escapeHtml(p.reason)}</td>
        </tr>`
      )
      .join("");
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  el("back-to-1-btn").addEventListener("click", () => {
    showBanner("");
    setStep(1);
  });

  // Start Extraction
  el("start-btn").addEventListener("click", async () => {
    showBanner("");
    const total = state.analysis.total_pages;
    const startPage = Math.max(1, Number(el("start-page").value) || 1);
    const endPage = Number(el("end-page").value) || total;
    if (startPage > total || endPage < startPage || endPage > total) {
      showBanner(`Please enter a valid page range between 1 and ${total}.`, "error");
      return;
    }

    const payload = {
      doc_id: state.docId,
      languages: Array.from(state.selectedLangs),
      start_page: startPage,
      end_page: endPage,
      mode: el("mode-select").value,
      backend: el("backend-select").value,
      dpi: Number(el("dpi-select").value),
      output_name: el("output-name").value.trim() || null,
      include_page_markers: el("opt-markers").checked,
      include_header: el("opt-header").checked,
      highlight_bold: el("opt-bold").checked,
      preprocess_images: el("opt-preprocess").checked,
    };

    try {
      const res = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const job = await res.json();
      if (!res.ok) throw new Error(job.detail || "Could not start extraction job.");

      state.activeJobId = job.job_id;
      state.lastEndPage = endPage;
      resetProgressUI(job, startPage, endPage, payload.languages);
      setStep(3);
      streamJobProgress(job.job_id);
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  function resetProgressUI(job, startPage, endPage, langs) {
    el("progress-title").textContent = "3. Extracting Draft Text…";
    el("progress-subtitle").textContent = `${job.file_name} · pages ${startPage}–${endPage} · ${langs.map((c) => LANG_LABELS[c] || c).join(" + ")}`;
    el("progress-percent").textContent = "0%";
    el("progress-pages").textContent = `0 / ${endPage - startPage + 1} pages`;
    el("progress-fill").style.width = "0%";
    el("progress-status").textContent = "Initializing…";
    el("stat-elapsed").textContent = "0.0s";
    el("stat-eta").textContent = "—";
    el("stat-speed").textContent = "—";
    el("stat-words").textContent = "0";
    el("stat-split").textContent = "0 / 0";
    el("stat-ocr-conf").textContent = "—";
    el("activity-log").innerHTML = "";
    el("cancel-btn").disabled = false;
    el("cancel-btn").textContent = "Stop & Save Partial";
  }

  function appendLog(msg, cls = "") {
    const log = el("activity-log");
    const div = document.createElement("div");
    div.className = `log-line ${cls}`;
    const time = new Date().toLocaleTimeString([], { hour12: false });
    div.textContent = `[${time}] ${msg}`;
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
  }

  function streamJobProgress(jobId) {
    if (state.eventSource) state.eventSource.close();
    const es = new EventSource(`/api/jobs/${jobId}/events`);
    state.eventSource = es;

    es.addEventListener("progress", (e) => {
      const ev = JSON.parse(e.data);
      el("progress-percent").textContent = `${ev.percent.toFixed(1)}%`;
      el("progress-pages").textContent = `${ev.completed_pages} / ${ev.total_pages} pages`;
      el("progress-fill").style.width = `${Math.min(100, ev.percent)}%`;
      el("progress-status").textContent = ev.message;
      el("stat-elapsed").textContent = formatDuration(ev.elapsed_seconds);
      el("stat-eta").textContent = ev.done ? "0.0s" : formatDuration(ev.eta_seconds);
      el("stat-speed").textContent = ev.avg_seconds_per_page > 0 ? `${ev.avg_seconds_per_page.toFixed(2)}s/p` : "—";
      el("stat-words").textContent = Number(ev.total_words || 0).toLocaleString();
      el("stat-split").textContent = `${ev.direct_pages} / ${ev.ocr_pages}`;
      el("stat-ocr-conf").textContent = ev.avg_ocr_confidence !== null && ev.avg_ocr_confidence !== undefined
        ? `${ev.avg_ocr_confidence.toFixed(1)}%`
        : "—";
      appendLog(ev.warning ? `${ev.message} — ⚠ ${ev.warning}` : ev.message, ev.method);
    });

    es.addEventListener("finished", async (e) => {
      es.close();
      state.eventSource = null;
      const payload = JSON.parse(e.data);
      if (payload.status === "failed") {
        showBanner(`Extraction failed: ${payload.error || "Unknown error"}`, "error");
        el("progress-title").textContent = "Extraction Failed";
        el("cancel-btn").disabled = true;
        return;
      }
      await openReviewEditor(jobId, payload.summary, payload.status);
    });

    es.onerror = () => {
      appendLog("Connection interrupted; checking job status…", "error");
    };
  }

  el("cancel-btn").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    el("cancel-btn").disabled = true;
    el("cancel-btn").textContent = "Stopping…";
    await fetch(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
  });

  async function openReviewEditor(jobId, summary, status) {
    const res = await fetch(`/api/jobs/${jobId}/output`);
    const data = await res.json();

    el("done-title").textContent =
      status === "cancelled" ? "4. Partial Draft Saved (Cancelled)" : "4. Draft Ready for Proofreading";

    if (summary) {
      el("done-summary").textContent =
        `Pages ${summary.start_page}–${summary.end_page} (${summary.completed_pages} done) · ` +
        `${summary.direct_pages} direct / ${summary.ocr_pages} OCR · ` +
        `${Number(summary.total_words).toLocaleString()} words · ${formatDuration(summary.elapsed_seconds)}`;

      const warnBox = el("done-warnings");
      if (summary.warnings && summary.warnings.length) {
        warnBox.innerHTML = summary.warnings.map((w) => `<div>⚠ ${escapeHtml(w)}</div>`).join("");
        warnBox.classList.remove("hidden");
      } else {
        warnBox.classList.add("hidden");
      }
    }

    el("editor-filename").textContent = data.output_name;
    el("draft-editor").value = data.content || "";
    updateEditorStats();
    el("download-link").href = `/api/jobs/${jobId}/download`;
    el("download-link").setAttribute("download", data.output_name);

    // Show "Extract Next Range" if we didn't finish the whole book
    const totalPages = state.analysis?.total_pages || 0;
    const nextBtn = el("next-range-btn");
    if (totalPages && state.lastEndPage < totalPages) {
      nextBtn.classList.remove("hidden");
      nextBtn.textContent = `Extract Next Range (p.${state.lastEndPage + 1}+) →`;
    } else {
      nextBtn.classList.add("hidden");
    }

    setStep(4);
  }

  function updateEditorStats() {
    const text = el("draft-editor").value;
    const words = text.trim() ? text.trim().split(/\s+/).length : 0;
    el("editor-stats").textContent = `${words.toLocaleString()} words · ${text.length.toLocaleString()} chars`;
  }
  el("draft-editor").addEventListener("input", updateEditorStats);

  el("save-edits-btn").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    const btn = el("save-edits-btn");
    btn.disabled = true;
    try {
      const res = await fetch(`/api/jobs/${state.activeJobId}/output`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: el("draft-editor").value }),
      });
      if (!res.ok) throw new Error("Failed to save edits.");
      showBanner("Draft edits saved! Download button will include your changes.", "info");
      setTimeout(() => showBanner(""), 3500);
    } catch (err) {
      showBanner(err.message, "error");
    } finally {
      btn.disabled = false;
    }
  });

  el("next-range-btn").addEventListener("click", () => {
    if (!state.analysis) return;
    const total = state.analysis.total_pages;
    const nextStart = Math.min(total, state.lastEndPage + 1);
    const nextEnd = Math.min(total, nextStart + 24);
    el("start-page").value = nextStart;
    el("end-page").value = nextEnd;
    const base = state.analysis.file_name.replace(/\.pdf$/i, "");
    el("output-name").value = `${base}_p${nextStart}-${nextEnd}_draft.txt`;
    updateRangeSummary();
    showBanner("");
    setStep(2);
  });

  el("new-pdf-btn").addEventListener("click", () => {
    state.selectedFile = null;
    state.docId = null;
    state.analysis = null;
    state.activeJobId = null;
    el("selected-file-label").textContent = "Supports digital text PDFs, scanned image PDFs, and hybrid books";
    el("local-path-input").value = "";
    fileInput.value = "";
    showBanner("");
    setStep(1);
  });

  loadSystemStatus();

  // ---- Mode Tabs & TXT -> Mobile EPUB ----
  let epubSelectedFile = null;
  let epubJobId = null;

  function switchMode(mode) {
    document.querySelectorAll(".mode-tab").forEach((t) => {
      t.classList.toggle("active", t.dataset.mode === mode);
    });
    el("pdf-workflow").classList.toggle("hidden", mode !== "pdf");
    el("epub-workflow").classList.toggle("hidden", mode !== "epub");
    showBanner("");
  }

  document.querySelectorAll(".mode-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchMode(tab.dataset.mode));
  });

  const epubDrop = el("epub-dropzone");
  const epubInput = el("epub-file-input");
  el("epub-browse-btn").addEventListener("click", (e) => {
    e.stopPropagation();
    epubInput.click();
  });
  epubDrop.addEventListener("click", () => epubInput.click());
  epubDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    epubDrop.classList.add("dragover");
  });
  epubDrop.addEventListener("dragleave", () => epubDrop.classList.remove("dragover"));
  epubDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    epubDrop.classList.remove("dragover");
    const f = e.dataTransfer.files[0];
    if (f) chooseEpubFile(f);
  });
  epubInput.addEventListener("change", () => {
    if (epubInput.files[0]) chooseEpubFile(epubInput.files[0]);
  });

  function chooseEpubFile(file) {
    epubSelectedFile = file;
    epubJobId = null;
    el("epub-selected-label").textContent = `Selected: ${file.name} (${formatSize(file.size)})`;
    el("epub-local-path").value = "";
    if (!el("epub-title").value.trim()) {
      el("epub-title").value = file.name.replace(/\.txt$/i, "").replace(/_/g, " ");
    }
    showBanner("");
  }

  el("send-to-epub-btn").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    // Save any inline edits before converting to EPUB
    await fetch(`/api/jobs/${state.activeJobId}/output`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: el("draft-editor").value }),
    });
    epubSelectedFile = null;
    epubJobId = state.activeJobId;
    el("epub-local-path").value = "";
    el("epub-selected-label").textContent = `Using current draft: ${el("editor-filename").textContent}`;
    el("epub-title").value = el("editor-filename").textContent.replace(/_draft\.txt$|\.txt$/i, "").replace(/_/g, " ");
    switchMode("epub");
  });

  el("epub-build-btn").addEventListener("click", async () => {
    showBanner("");
    const localPath = el("epub-local-path").value.trim();
    if (!epubSelectedFile && !localPath && !epubJobId) {
      showBanner("Please select a .txt file, enter a local path, or send a draft from Step 4.", "error");
      return;
    }

    const btn = el("epub-build-btn");
    btn.disabled = true;
    btn.textContent = "Building Mobile EPUB…";

    try {
      const fd = new FormData();
      if (epubJobId) {
        fd.append("job_id", epubJobId);
      } else if (epubSelectedFile) {
        fd.append("file", epubSelectedFile);
      } else {
        fd.append("local_path", localPath);
      }
      fd.append("title", el("epub-title").value.trim());
      fd.append("author", el("epub-author").value.trim() || "Unknown");
      fd.append("max_chars", el("epub-max-chars").value || "2200");
      fd.append("max_lines", el("epub-max-lines").value || "42");
      fd.append("flow_pages", el("epub-flow").checked ? "true" : "false");
      fd.append("include_page_numbers", el("epub-page-nums").checked ? "true" : "false");
      fd.append("highlight_mantras", el("epub-mantras").checked ? "true" : "false");

      const res = await fetch("/api/epub", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to build EPUB.");

      el("epub-stat-src").textContent = data.source_page_count;
      el("epub-stat-out").textContent = data.epub_page_count;
      el("epub-stat-split").textContent = data.split_source_pages;
      el("epub-stat-lang").textContent = data.language;

      const wb = el("epub-warnings");
      if (data.warnings && data.warnings.length) {
        wb.innerHTML = data.warnings.map((w) => `<div>⚠ ${escapeHtml(w)}</div>`).join("");
        wb.classList.remove("hidden");
      } else {
        wb.classList.add("hidden");
      }

      el("epub-download-link").href = `/api/epub/${data.epub_id}/download`;
      el("epub-download-link").setAttribute("download", data.epub_name);
      el("epub-map-link").href = `/api/epub/${data.epub_id}/map`;
      el("epub-map-link").setAttribute("download", data.map_name);

      el("epub-map-body").innerHTML = (data.mappings || [])
        .map(
          (m) => `
          <tr>
            <td>Page ${m.source_page}</td>
            <td><strong>${escapeHtml(m.epub_label)}</strong></td>
            <td>${m.source_chars}</td>
            <td>${escapeHtml(m.status)}</td>
          </tr>`
        )
        .join("");

      el("epub-result").classList.remove("hidden");
    } catch (err) {
      showBanner(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Build Mobile EPUB & Mapping Log";
    }
  });
})();
