const el = id => document.getElementById(id);
const form = el("form");
const ticket = el("ticket");
const runButton = el("run");
const exampleButton = el("example");
const identityExample = el("identity-example");
const resetButton = el("reset");
const copyButton = el("copy-result");
const statusLine = el("status");
const example = "Yesterday I noticed an unauthorized charge of $450 on my Visa credit card. I am frustrated because the bank rejected my dispute and the charge is still on my statement.";

let result = null;

function setStatus(state, message) {
  form.dataset.state = state;
  statusLine.dataset.state = state;
  statusLine.textContent = message;
}

function syncControls() {
  const busy = form.dataset.state === "busy";
  const length = ticket.value.length;
  el("count").textContent = length.toLocaleString() + " / 50,000";
  ticket.readOnly = busy;
  exampleButton.disabled = busy;
  identityExample.disabled = busy;
  runButton.disabled = busy;
  runButton.setAttribute("aria-busy", String(busy));
  if (resetButton) resetButton.disabled = busy || length === 0;
  if (copyButton) copyButton.disabled = !result;
}

function clearResult() {
  result = null;
  el("correction").reset();
  showCorrection(false);
  el("feedback-status").textContent = "";
  el("wrong").textContent = "Mauvais routage";
  el("save-correction").disabled = false;
  el("output").hidden = true;
  el("empty").hidden = false;
  ticket.removeAttribute("aria-invalid");
  if (el("copy-status")) el("copy-status").textContent = "";
  setStatus("idle", "");
  syncControls();
}

function replaceTicket(value) {
  ticket.value = value;
  clearResult();
  ticket.focus();
}

ticket.addEventListener("input", clearResult);
exampleButton.addEventListener("click", () => replaceTicket(example));
identityExample.addEventListener("click", () => replaceTicket(
  "I reported identity theft after someone opened a credit card in my name. " +
  "The bank closed the card but the account still appears on my credit report. " +
  "Both the bank and the credit bureau say the other should correct it."
));
resetButton?.addEventListener("click", () => replaceTicket(""));

function annotate(data) {
  const target = el("annotation");
  const text = data.clean_text;
  // The API counts Unicode code points. Browser string offsets use UTF-16 code units.
  const offsets = [0];
  for (const char of text) offsets.push(offsets[offsets.length - 1] + char.length);
  const ranges = data.entities.map(entity => ({
    start: offsets[entity.start], end: offsets[entity.end], type: entity.type
  }));

  for (const phrase of data.key_phrases.filter(Boolean)) {
    const pattern = phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    for (const match of text.matchAll(new RegExp(pattern, "giu"))) {
      const start = match.index;
      const end = start + match[0].length;
      if (!ranges.some(range => range.start < end && start < range.end)) {
        ranges.push({start, end});
      }
    }
  }

  const fragment = document.createDocumentFragment();
  let position = 0;
  for (const range of ranges.sort((a, b) => a.start - b.start)) {
    fragment.append(text.slice(position, range.start));
    const mark = document.createElement(range.type ? "mark" : "u");
    mark.textContent = text.slice(range.start, range.end);
    if (range.type) {
      const label = document.createElement("small");
      label.textContent = range.type;
      mark.append(label);
    }
    fragment.append(mark);
    position = range.end;
  }
  fragment.append(text.slice(position));
  target.replaceChildren(fragment);
}

function referenceStatement(check) {
  const low = Math.round(check.margin_low * 100);
  const high = Math.round(check.margin_high * 100);
  const accuracy = (100 * check.reference_correct / check.reference_total).toFixed(1);
  return "For gaps of " + low + "–" + high + " points, the top choice matched the recorded product in " +
    check.reference_correct.toLocaleString() + " of " + check.reference_total.toLocaleString() +
    " validation complaints (" + accuracy + "%).";
}

function signalReadings(data) {
  const matchedWording = terms => [...new Set(terms)].map(term => "“" + term + "”").join(", ");
  let sentiment = "Tone undetermined";
  let sentimentEvidence = "No terms from the sentiment word list were found.";
  if (data.sentiment_matches.length) {
    const score = data.sentiment_score;
    sentiment = score > 0 ? "Positive wording" : score < 0 ? "Negative wording" : "Mixed wording";
    const signedScore = (score > 0 ? "+" : "") + score.toFixed(2);
    sentimentEvidence = matchedWording(data.sentiment_matches) + " · Wording score " + signedScore;
  }
  const urgency = data.urgency_matches.length ? "Priority cue found" : "Priority undetermined";
  const urgencyEvidence = data.urgency_matches.length
    ? matchedWording(data.urgency_matches) + " · Read in context before assigning priority."
    : "No terms from the urgency list were found. Assess priority from the full complaint.";
  return {sentiment, sentimentEvidence, urgency, urgencyEvidence};
}

function showCorrection(open) {
  el("correction").hidden = !open;
  el("wrong").setAttribute("aria-expanded", String(open));
  if (open) el("correct-product").focus();
}

el("wrong").addEventListener("click", () => showCorrection(el("correction").hidden));
el("cancel-correction").addEventListener("click", () => {
  showCorrection(false);
  el("wrong").focus();
});
el("correction").addEventListener("submit", async event => {
  event.preventDefault();
  const current = result;
  if (!current || el("save-correction").disabled) return;
  const status = el("feedback-status");
  status.textContent = "Saving…";
  status.className = "";
  el("save-correction").disabled = true;
  try {
    const response = await fetch("/feedback", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: ticket.value, predicted: current.product,
        model_id: current.model_id, correction: el("correct-product").value,
        save_vector: el("save-vector").checked})
    });
    const data = await response.json();
    if (result !== current) return;
    if (!response.ok) throw new Error(data.error);
    showCorrection(false);
    current.corrected = data.corrected;
    el("wrong").textContent = "Edit correction";
    status.textContent = "✓ Saved for review · " + data.corrected +
      (data.vector_saved ? " · Features included" : "");
    el("wrong").focus();
  } catch (error) {
    if (result !== current) return;
    status.className = "failure";
    status.textContent = error instanceof TypeError ? "Unable to connect. Try again." : error.message;
  } finally {
    if (result === current) el("save-correction").disabled = false;
  }
});

function renderEffects({terms, intercept, other_terms}) {
  const target = el("effects");
  target.replaceChildren();
  const max = Math.max(...terms.map(item => Math.abs(item.effect)), 1e-12);
  const signed = value => (value >= 0 ? "+" : "−") + Math.abs(value).toFixed(3);
  for (const positive of [true, false]) {
    const group = terms.filter(item => (item.effect > 0) === positive);
    if (!group.length) continue;
    const title = document.createElement("h4");
    title.textContent = positive ? "For the suggested product" : "For the alternative";
    target.append(title);
    for (const item of group) {
      const row = document.createElement("div");
      row.className = positive ? "effect" : "effect counter";
      const name = document.createElement("span");
      name.textContent = item.term + (item.count > 1 ? " ×" + item.count : "");
      const bar = document.createElement("span");
      bar.className = "track";
      bar.style.setProperty("--amount", (Math.abs(item.effect) / max * 100) + "%");
      const number = document.createElement("strong");
      number.textContent = signed(item.effect);
      row.append(name, bar, number);
      target.append(row);
    }
  }
  const total = terms.reduce((sum, item) => sum + item.effect, intercept + other_terms);
  el("effect-total").textContent = "Other terms " + signed(other_terms) +
    " · Intercept " + signed(intercept) + " · Total log odds " + signed(total);
}

function renderResult(data) {
  el("product").textContent = data.product;
  el("percent").textContent = (data.model_score * 100).toFixed(1) + "%";
  el("meter").value = data.model_score;
  const check = data.routing_check;
  if (!check || !check.reference_total) {
    throw new Error("Routing evidence is unavailable. Please try again.");
  }
  el("runner-up").textContent = check.runner_up;
  el("runner-percent").textContent = (100 * check.runner_up_score).toFixed(1) + "%";
  el("runner-meter").value = check.runner_up_score;
  el("gap").textContent = (100 * check.margin).toFixed(1) + "-point gap";
  el("reference-text").textContent = referenceStatement(check);
  const signals = signalReadings(data);
  for (const option of el("correct-product").options) {
    option.disabled = option.value === data.product;
  }
  el("sentiment-title").parentElement.dataset.tone = data.sentiment_score < 0 ? "negative"
    : data.sentiment_score > 0 ? "positive" : data.sentiment_matches.length ? "mixed" : "";
  el("urgency-title").parentElement.dataset.tone = data.urgency_matches.length ? "urgent" : "";
  renderEffects(data.explanation);
  el("sentiment-reading").textContent = signals.sentiment;
  el("sentiment-evidence").textContent = signals.sentimentEvidence;
  el("urgency-reading").textContent = signals.urgency;
  el("urgency-evidence").textContent = signals.urgencyEvidence;

  const phrases = el("phrases");
  phrases.replaceChildren();
  for (const phrase of data.key_phrases) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = phrase;
    phrases.append(chip);
  }
  if (!data.key_phrases.length) phrases.textContent = "No contributing two-word phrase.";
  annotate(data);
  result = data;
  el("empty").hidden = true;
  el("output").hidden = false;
}

function focusResult() {
  const heading = el("rt") || el("product");
  heading.tabIndex = -1;
  heading.focus();
}
el("mobile-result")?.addEventListener("click", focusResult);

copyButton?.addEventListener("click", async () => {
  if (!result) return;
  const current = result;
  const signals = signalReadings(current);
  const summary = [
    "Suggested product: " + current.product,
    ...(current.corrected ? ["User correction: " + current.corrected] : []),
    "Model score (uncalibrated): " + el("percent").textContent,
    "Closest alternative: " + current.routing_check.runner_up + " (" + el("runner-percent").textContent + ")",
    "Score gap: " + (100 * current.routing_check.margin).toFixed(1) + " percentage points",
    referenceStatement(current.routing_check),
    "The validation accuracy describes the group of complaints.",
    "Sentiment: " + signals.sentiment + ". " + signals.sentimentEvidence,
    "Urgency: " + signals.urgency + ". " + signals.urgencyEvidence,
    "Routing phrases: " + (current.key_phrases.join(", ") || "None")
  ].join("\n");
  const feedback = el("copy-status") || statusLine;
  try {
    await navigator.clipboard.writeText(summary);
    if (result === current) feedback.textContent = "Routing summary copied.";
  } catch {
    if (result === current) feedback.textContent = "Clipboard access is unavailable. Select the result text to copy it.";
  }
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (form.dataset.state === "busy") return;
  clearResult();
  if (!ticket.value.trim()) {
    setStatus("error", "Enter a complaint or use the example.");
    ticket.setAttribute("aria-invalid", "true");
    ticket.focus();
    return;
  }
  setStatus("busy", "Analyzing complaint…");
  syncControls();
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: ticket.value})
    });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
      if (response.status === 422 || response.status === 413) ticket.setAttribute("aria-invalid", "true");
      throw new Error(data?.error || "The service could not analyze the complaint. Try again.");
    }
    renderResult(data);
    setStatus("success", "Analysis complete.");
    if (window.matchMedia("(max-width: 760px)").matches) focusResult();
  } catch (error) {
    setStatus("error", error instanceof TypeError ? "Unable to reach SmartTriage. Check the connection and try again." : error.message);
  } finally {
    syncControls();
    if (ticket.getAttribute("aria-invalid") === "true") ticket.focus();
  }
});

clearResult();
