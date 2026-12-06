"use strict";

const KEY_STORAGE = "cited-api-key";
const ABSTAIN_REASONS = {
  low_retrieval_score: "The handbook has nothing close enough to this question.",
  llm_insufficient_evidence: "The retrieved passages do not contain an answer.",
  no_supported_sentences:
    "The model drafted an answer, but none of its sentences could be verified against the sources.",
  malformed_llm_output: "The model returned an unusable response. Try again.",
};
const ERROR_MESSAGES = {
  unauthorized: "The API key is missing or not valid.",
  busy: "The server is busy. Try again in a few seconds.",
  llm_unavailable: "The language model is unavailable right now. Try again shortly, or use Search only.",
  index_unavailable: "The search index is unavailable right now. Try again shortly.",
  validation_error: "The question was rejected as invalid.",
};

const form = document.getElementById("form");
const keyInput = document.getElementById("api-key");
const question = document.getElementById("question");
const searchOnly = document.getElementById("search-only");
const askButton = document.getElementById("ask");
const result = document.getElementById("result");

function el(tag, { className, text } = {}, children = []) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  for (const child of children) node.append(child);
  return node;
}

function showMessage(title, detail, isError) {
  const box = el("div", { className: isError ? "message error" : "message" });
  box.append(el("strong", { text: title }));
  if (detail) box.append(detail);
  result.replaceChildren(box);
}

function renderAnswerText(text) {
  const p = el("p", { className: "answer" });
  const parts = text.split(/\[(\d+)\]/);
  parts.forEach((part, i) => {
    if (i % 2 === 0) {
      p.append(part);
      return;
    }
    const button = el("button", { text: `[${part}]` });
    button.type = "button";
    button.setAttribute("aria-label", `Citation ${part}`);
    button.addEventListener("click", () => focusCitation(part));
    p.append(el("sup", { className: "ref" }, [button]));
  });
  return p;
}

function focusCitation(n) {
  const card = document.getElementById(`citation-${n}`);
  if (!card) return;
  for (const other of result.querySelectorAll(".card.highlight")) {
    other.classList.remove("highlight");
  }
  card.classList.add("highlight");
  card.scrollIntoView({ behavior: "smooth", block: "center" });
}

function sourceTitle(title, url) {
  const line = el("div", { className: "title" });
  if (!url) {
    line.textContent = title;
    return line;
  }
  const link = el("a", { text: title });
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  line.append(link);
  return line;
}

function sourceMeta(headingPath, page) {
  const bits = [];
  if (headingPath.length) bits.push(headingPath.join(" > "));
  if (page !== null && page !== undefined) bits.push(`page ${page}`);
  return el("div", { className: "meta", text: bits.join(" · ") });
}

function citationCard(c) {
  const card = el("article", { className: "card" }, [
    sourceTitle(`[${c.n}] ${c.title}`, c.url),
    sourceMeta(c.heading_path, c.page),
    el("blockquote", { text: c.quote }),
  ]);
  card.id = `citation-${c.n}`;
  return card;
}

function hitCard(hit, rank) {
  return el("article", { className: "card" }, [
    sourceTitle(`${rank}. ${hit.title}`, hit.url),
    sourceMeta(hit.heading_path, hit.page),
    el("div", { className: "meta", text: `${hit.source_path} · score ${hit.score.toFixed(2)}` }),
    el("p", { className: "excerpt", text: hit.text }),
  ]);
}

function removedSentences(dropped) {
  const list = el("ul");
  for (const d of dropped) {
    list.append(el("li", { text: d.text }));
  }
  return el("details", { className: "removed" }, [
    el("summary", { text: `Removed — couldn't verify (${dropped.length})` }),
    list,
  ]);
}

function timingsLine(timings) {
  const text = Object.entries(timings)
    .map(([name, ms]) => `${name} ${Math.round(ms)} ms`)
    .join(" · ");
  return el("div", { className: "timings", text });
}

function renderAsk(data) {
  const nodes = [];
  if (data.abstained) {
    const reason = ABSTAIN_REASONS[data.abstain_reason] || data.abstain_reason;
    const box = el("div", { className: "message" }, [
      el("strong", { text: "No answer" }),
      document.createTextNode(reason),
    ]);
    nodes.push(box);
  } else {
    nodes.push(renderAnswerText(data.answer));
    nodes.push(el("h2", { text: "Sources" }));
    nodes.push(...data.citations.map(citationCard));
  }
  if (data.dropped_sentences.length) nodes.push(removedSentences(data.dropped_sentences));
  nodes.push(timingsLine(data.timings_ms));
  result.replaceChildren(...nodes);
}

function renderSearch(data) {
  if (!data.hits.length) {
    showMessage("No results", null, false);
    return;
  }
  result.replaceChildren(
    el("h2", { text: "Search results" }),
    ...data.hits.map((hit, i) => hitCard(hit, i + 1)),
    timingsLine(data.timings_ms),
  );
}

async function errorMessage(response) {
  let code = null;
  try {
    code = (await response.json()).error;
  } catch {
    code = null;
  }
  const message = ERROR_MESSAGES[code] || `The server returned an error (HTTP ${response.status}).`;
  const retryAfter = response.headers.get("Retry-After");
  return retryAfter ? `${message} Retry after ${retryAfter} s.` : message;
}

async function submit(event) {
  event.preventDefault();
  const useSearch = searchOnly.checked;
  const body = useSearch ? { query: question.value } : { question: question.value };
  const headers = { "Content-Type": "application/json" };
  if (keyInput.value) headers["X-API-Key"] = keyInput.value;

  askButton.disabled = true;
  showMessage(useSearch ? "Searching..." : "Asking...", null, false);
  try {
    const response = await fetch(useSearch ? "/search" : "/ask", {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      showMessage("Request failed", document.createTextNode(await errorMessage(response)), true);
      return;
    }
    const data = await response.json();
    if (useSearch) renderSearch(data);
    else renderAsk(data);
  } catch {
    showMessage("Network error", document.createTextNode("Could not reach the server."), true);
  } finally {
    askButton.disabled = false;
  }
}

keyInput.value = sessionStorage.getItem(KEY_STORAGE) || "";
keyInput.addEventListener("input", () => sessionStorage.setItem(KEY_STORAGE, keyInput.value));
form.addEventListener("submit", submit);
for (const chip of document.querySelectorAll("#examples .chip")) {
  chip.addEventListener("click", () => {
    question.value = chip.textContent;
    question.focus();
  });
}
