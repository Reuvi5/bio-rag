"use strict";

const CITE = /\[([A-Za-z0-9][A-Za-z0-9_.\-]*::\d{3,6})\]/g;
const $ = (id) => document.getElementById(id);
let lastRun = null;
let demo = { available: false, loaded: false };

function esc(value) {
  return String(value == null ? "" : value)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.detail || body.error || `${response.status} ${response.statusText}`);
  }
  return body;
}

/* ---------------------------------------------------------------- status */

async function refreshStatus() {
  try {
    const data = await api("/api/status");
    const corpus = data.corpus || {};
    $("s-docs").textContent = corpus.documents ?? 0;
    $("s-chunks").textContent = corpus.chunks ?? 0;
    $("s-words").textContent = (corpus.words ?? 0).toLocaleString();
    $("s-files").textContent = data.corpus_files_on_disk ?? 0;
    $("s-chunking").textContent = (data.settings || {}).chunk_mode || "—";
    const embed = corpus.embedding || {};
    $("s-embed").textContent = embed.provider
      ? `${embed.provider} (${embed.dim}d)`
      : (data.settings || {}).embed_provider || "—";
    $("s-llm").textContent = (data.settings || {}).llm_provider || "—";
    $("s-floor").textContent = (data.gate || {}).effective_dense_floor ?? "—";
    // The demo describes itself, in a file shipped beside its index. Deriving
    // it from env vars here is what told a visitor the demo was missing while
    // 633 of its documents sat loaded in the index.
    demo = data.demo || { available: false, loaded: false };
    if (demo.person) $("demo-person").textContent = demo.person;
    if (demo.blurb) $("demo-blurb").textContent = demo.blurb;
    $("demo-pages").textContent = (demo.pages ?? corpus.documents ?? 0).toLocaleString();
    $("demo-chunks").textContent = (demo.chunks ?? corpus.chunks ?? 0).toLocaleString();
    $("demo-ready").hidden = !demo.available;
    $("demo-unavailable").hidden = demo.available;
    renderRuns(data.runs || []);
  } catch (error) {
    console.error(error);
  }
}

function renderRuns(runs) {
  const target = $("runs");
  if (!runs.length) {
    target.innerHTML = '<tr><td class="hint">none yet</td></tr>';
    return;
  }
  target.innerHTML = runs.slice(0, 12).map((id) =>
    `<tr><td><a href="#" data-run="${esc(id)}">${esc(id)}</a></td></tr>`
  ).join("");
  target.querySelectorAll("a[data-run]").forEach((link) => {
    link.addEventListener("click", async (event) => {
      event.preventDefault();
      await loadRun(link.dataset.run);
    });
  });
}

/* ------------------------------------------------------------------ jobs */

async function pollJob(jobId, barId, labelId) {
  const bar = $(barId);
  const label = $(labelId);
  for (;;) {
    const job = await api(`/api/jobs/${jobId}`);
    const progress = job.progress || {};
    const pct = progress.total ? Math.round((progress.current / progress.total) * 100) : 0;
    bar.style.width = `${job.state === "done" ? 100 : pct}%`;
    label.textContent = job.state === "done"
      ? "done"
      : `${job.state}: ${progress.label || ""} ${progress.total ? `(${progress.current}/${progress.total})` : ""}`;
    if (job.state === "done") return job.result;
    if (job.state === "error") throw new Error(job.error);
    await new Promise((resolve) => setTimeout(resolve, 700));
  }
}

/* --------------------------------------------------------------- actions */

// One run, wherever it was started from. The three entry points differ only in
// what they put in here and which progress bar they draw to.
async function doRun({ person, canary, terms, bar, label, errorBox, button }) {
  const box = $(errorBox);
  box.innerHTML = "";
  button.disabled = true;
  try {
    const started = await api("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        person,
        canary_question: canary,
        canary_terms: terms,
        top_k: Number($("topk").value) || 6,
      }),
    });
    lastRun = await pollJob(started.job.id, bar, label);
    renderRun(lastRun);
    await refreshStatus();
    return lastRun;
  } catch (error) {
    box.innerHTML = `<div class="error">${esc(error.message)}</div>`;
    throw error;
  } finally {
    button.disabled = false;
  }
}

function splitTerms(value) {
  return (value || "").split(",").map((t) => t.trim()).filter(Boolean);
}

// One button, whatever state the index is in. If somebody has indexed their
// own pages over the demo, put the demo back first rather than making the
// visitor find a second button and understand why it is there.
async function runDemo() {
  if (!demo.available) return;
  const button = $("btn-demo");
  const box = $("demo-error");
  box.innerHTML = "";
  if (!demo.person) {
    box.innerHTML = '<div class="error">the shipped demo has no demo.json saying who it is about</div>';
    return;
  }
  try {
    if (!demo.loaded) {
      button.disabled = true;
      $("label-demo").textContent = "loading the demo corpus…";
      await api("/api/demo/restore", { method: "POST" });
      await refreshStatus();
    }
    await doRun({
      person: demo.person,
      canary: demo.canary || "",
      terms: demo.canary_terms || [],
      bar: "bar-demo",
      label: "label-demo",
      errorBox: "demo-error",
      button,
    });
  } catch (_) {
    $("label-demo").textContent = "";
  } finally {
    button.disabled = false;
  }
}

// Upload, index and run, as one press. Clearing first is not a convenience:
// pages left over from somebody else stay eligible for retrieval, get cited,
// and the story reads perfectly while describing the wrong person.
async function runOwn() {
  const button = $("btn-own");
  const box = $("own-error");
  const label = $("label-own");
  const files = $("files");
  const person = $("person").value.trim();
  const canary = $("canary").value.trim();

  box.innerHTML = "";
  const missing = [];
  if (!files.files.length) missing.push("choose a file");
  if (person.length < 2) missing.push("say who the pages are about");
  if (canary.length < 5) missing.push("name one true thing that is not in the pages");
  if (missing.length) {
    box.innerHTML = `<div class="error">Still needed: ${esc(missing.join(", "))}.</div>`;
    return;
  }

  button.disabled = true;
  try {
    label.textContent = "clearing what was loaded before…";
    await api("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ corpus: true }),
    });
    lastRun = null;

    label.textContent = "uploading…";
    const body = new FormData();
    for (const file of files.files) body.append("files", file);
    const uploaded = await api("/api/upload", { method: "POST", body });
    if (!uploaded.written) {
      throw new Error(
        "nothing was accepted from that upload" +
        (uploaded.skipped && uploaded.skipped.length
          ? `; skipped ${uploaded.skipped.length} file(s) of an unsupported type`
          : "")
      );
    }
    label.textContent = `uploaded ${uploaded.written} file(s), indexing…`;

    const ingestJob = await api("/api/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force: false }),
    });
    await pollJob(ingestJob.job.id, "bar-own", "label-own");

    await doRun({
      person,
      canary,
      terms: splitTerms($("terms").value),
      bar: "bar-own",
      label: "label-own",
      errorBox: "own-error",
      button,
    });
  } catch (error) {
    if (!box.innerHTML) box.innerHTML = `<div class="error">${esc(error.message)}</div>`;
    label.textContent = "stopped";
  } finally {
    button.disabled = false;
  }
}

function showMode(mode) {
  document.querySelectorAll(".mode-tabs [role=tab]").forEach((tab) => {
    tab.setAttribute("aria-selected", String(tab.dataset.mode === mode));
  });
  $("mode-demo").hidden = mode !== "demo";
  $("mode-own").hidden = mode !== "own";
}

/* ------------------------------------------------------------- rendering */

function withCitations(text) {
  return esc(text).replace(CITE, (_, id) =>
    `<span class="cite" data-chunk="${esc(id)}" title="Show this chunk">${esc(id)}</span>`
  );
}

function storyHtml(text) {
  if (!text) return '<p class="empty">No story.</p>';
  return text.split(/\n{2,}/).map((block) => {
    const trimmed = block.trim();
    if (!trimmed) return "";
    if (trimmed.startsWith("## ")) return `<h2>${esc(trimmed.slice(3))}</h2>`;
    if (trimmed.startsWith("# ")) return `<h2>${esc(trimmed.slice(2))}</h2>`;
    return `<p>${withCitations(trimmed)}</p>`;
  }).join("");
}

function statusTag(status) {
  const cls = status === "cited" || status === "refusal" || status === "heading"
    ? "ok" : (status === "weak_support" ? "warn" : "bad");
  return `<span class="tag ${cls}">${esc(status)}</span>`;
}

function renderRun(run) {
  if (!run) return;
  const summary = run.summary || {};

  $("panel-story").innerHTML =
    `<p class="hint">${esc(summary.story_claims ?? 0)} sentences, `
    + `${esc(summary.story_traceable ?? 0)} traceable to a retrieved chunk, `
    + `${esc(summary.story_flagged ?? 0)} flagged. Click any citation to read the source.</p>`
    + `<div class="story">${storyHtml(run.story)}</div>`;

  $("panel-answers").innerHTML = (run.answers || []).map((answer) => `
    <div class="qa">
      <div class="q">${esc(answer.query_id)}. ${esc(answer.question)}</div>
      <div class="a">${answer.refused
        ? '<span class="tag warn">not in the sources</span>'
        : withCitations(answer.answer)}</div>
      <div class="meta">${esc(answer.section)} &middot; ${answer.chunk_ids.length} chunk(s)
        &middot; model ${answer.llm_called ? "called" : "not called"}
        ${answer.chunk_ids.map((id) => `<span class="cite" data-chunk="${esc(id)}">${esc(id)}</span>`).join(" ")}
      </div>
    </div>`).join("") || '<p class="empty">No answers.</p>';

  const rows = [];
  const pushAudit = (label, audit) => {
    if (!audit) return;
    (audit.sentences || []).filter((s) => s.flagged).forEach((s) => {
      rows.push(`<tr><td>${esc(label)}</td><td>${statusTag(s.status)}</td>
        <td class="num">${(s.support ?? 0).toFixed(2)}</td>
        <td>${esc(s.text)}<br><span class="meta">${esc(s.note || "")}</span></td></tr>`);
    });
  };
  pushAudit("story", run.story_audit);
  (run.answers || []).forEach((answer) => pushAudit(answer.query_id, answer.audit));

  $("panel-audit").innerHTML = `
    <h3>Totals</h3>
    <table><tbody>
      <tr><td>queries run</td><td class="num">${esc(summary.queries_run ?? 0)}</td></tr>
      <tr><td>answered "not in the sources"</td><td class="num">${esc(summary.queries_refused ?? 0)}</td></tr>
      <tr><td>queries that retrieved nothing</td><td class="num">${esc(summary.queries_with_no_retrieval ?? 0)}</td></tr>
      <tr><td>model calls</td><td class="num">${esc(summary.llm_calls ?? 0)}</td></tr>
      <tr><td>unique chunks used</td><td class="num">${esc(summary.unique_chunks_used ?? 0)}</td></tr>
      <tr><td>answer claims traceable</td><td class="num">${esc(summary.answer_traceable ?? 0)} / ${esc(summary.answer_claims ?? 0)}</td></tr>
      <tr><td>story claims traceable</td><td class="num">${esc(summary.story_traceable ?? 0)} / ${esc(summary.story_claims ?? 0)}</td></tr>
    </tbody></table>
    <h3>Flagged sentences ${rows.length ? `(${rows.length})` : ""}</h3>
    ${rows.length
      ? `<table><thead><tr><th>where</th><th>status</th><th>support</th><th>sentence</th></tr></thead><tbody>${rows.join("")}</tbody></table>`
      : '<p class="hint">Nothing flagged: every generated claim cites a chunk that was actually retrieved.</p>'}`;

  const canary = run.canary;
  $("panel-canary").innerHTML = canary ? `
    <h3>${canary.passed ? '<span class="tag ok">pass</span>' : '<span class="tag bad">fail</span>'}
      ${esc(canary.question)}</h3>
    <p><strong>Answer:</strong> ${withCitations(canary.answer)}</p>
    <p class="hint">${esc(canary.note || "")}</p>
    <h3>Keyword counts in the corpus</h3>
    ${Object.keys(canary.corpus_hits || {}).length
      ? `<table><tbody>${Object.entries(canary.corpus_hits).map(([term, count]) =>
          `<tr><td>${esc(term)}</td><td class="num">${esc(count)} chunk(s)</td></tr>`).join("")}</tbody></table>`
      : '<p class="hint">No keywords given. Add some so the write-up can prove the fact is absent.</p>'}
    <h3>Retrieved</h3>
    <p class="meta">${(canary.retrieved_chunk_ids || []).map((id) =>
        `<span class="cite" data-chunk="${esc(id)}">${esc(id)}</span>`).join(" ") || "nothing cleared the gate"}</p>`
    : '<p class="empty">No canary question was given for this run.</p>';

  $("panel-logs").innerHTML = `
    <p class="hint">Run <code>${esc(run.run_id)}</code> written to <code>${esc(run.log_dir)}</code></p>
    <p>${["run.json", "queries.jsonl", "story.json", "story.md", "audit.md", "canary.json"].map((name) =>
      `<a href="/api/runs/${encodeURIComponent(run.run_id)}/files/${name}" target="_blank">${name}</a>`
    ).join(" &middot; ")}</p>
    <h3>Summary</h3><pre>${esc(JSON.stringify(summary, null, 2))}</pre>
    <h3>First query record</h3>
    <pre>${esc(JSON.stringify((run.answers || [])[0] || {}, null, 2))}</pre>`;

  bindCitations();
}

async function loadRun(runId) {
  try {
    const data = await api(`/api/runs/${encodeURIComponent(runId)}`);
    const story = data.story || {};
    lastRun = {
      run_id: runId,
      person: (data.run || {}).person,
      summary: (data.run || {}).summary || data.run || {},
      story: story.text || "",
      story_audit: story.audit || null,
      log_dir: `data/logs/${runId}`,
      canary: null,
      answers: (data.queries || []).map((record) => ({
        query_id: record.query_id,
        section: record.section,
        question: record.question,
        answer: record.answer,
        refused: record.refused,
        llm_called: record.llm_called,
        chunk_ids: record.retrieved_chunk_ids || [],
        audit: record.audit,
      })),
    };
    renderRun(lastRun);
  } catch (error) {
    $("panel-story").innerHTML = `<div class="error">could not open that run: ${esc(error.message)}</div>`;
  }
}

/* ---------------------------------------------------------------- drawer */

function bindCitations() {
  document.querySelectorAll(".cite[data-chunk]").forEach((node) => {
    node.addEventListener("click", () => showChunk(node.dataset.chunk));
  });
}

async function showChunk(chunkId) {
  const drawer = $("drawer");
  $("drawer-id").textContent = chunkId;
  $("drawer-title").textContent = "loading...";
  $("drawer-text").textContent = "";
  $("drawer-link").innerHTML = "";
  drawer.classList.add("open");
  try {
    const data = await api(`/api/chunks?ids=${encodeURIComponent(chunkId)}`);
    const chunk = (data.chunks || {})[chunkId];
    if (!chunk) {
      $("drawer-title").textContent = "Not found in the index";
      $("drawer-text").textContent =
        "This ID is not in the current index. If it appeared in generated text, the model invented it.";
      return;
    }
    $("drawer-title").textContent = chunk.title || chunk.doc_id;
    $("drawer-text").textContent = chunk.text;
    $("drawer-link").innerHTML = (chunk.source_url
      ? `<a href="${esc(chunk.source_url)}" target="_blank" rel="noopener">${esc(chunk.source_url)}</a> &middot; `
      : "") + `chars ${esc(chunk.char_start)}–${esc(chunk.char_end)} of ${esc(chunk.doc_id)}`;
  } catch (error) {
    $("drawer-title").textContent = "Error";
    $("drawer-text").textContent = error.message;
  }
}

/* ------------------------------------------------------------------ init */

// Scoped to the results tabs. An unscoped '[role=tab]' also catches the mode
// tabs above, which have no data-tab, and panel-undefined throws on the first
// click anywhere.
const RESULT_TABS = '.result-tabs [role="tab"]';
document.querySelectorAll(RESULT_TABS).forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(RESULT_TABS).forEach((other) => {
      const selected = other === tab;
      other.setAttribute("aria-selected", String(selected));
      $(`panel-${other.dataset.tab}`).hidden = !selected;
    });
  });
});

// Once the visitor has typed here it is theirs, and no later status refresh
// may put the deployment's default back over the top of it.
$("person").addEventListener("input", (event) => {
  event.target.dataset.touched = "1";
});

document.querySelectorAll(".mode-tabs [role=tab]").forEach((tab) => {
  tab.addEventListener("click", () => showMode(tab.dataset.mode));
});
$("btn-demo").addEventListener("click", runDemo);
$("btn-own").addEventListener("click", runOwn);

$("drawer-close").addEventListener("click", () => $("drawer").classList.remove("open"));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") $("drawer").classList.remove("open");
});

refreshStatus();
