"use strict";

const OUTCOMES = {
  correct: "Correct",
  invalid_program: "Not a valid program",
  execution_error: "Program could not run",
  wrong_scale: "Off by a factor of 100",
  wrong_order: "Right inputs, wrong order",
  wrong_inputs: "Right operations, wrong inputs",
  wrong_operations: "Right inputs, wrong operations",
  wrong_operations_and_inputs: "Wrong operations and inputs",
};
const SYMBOLS = { add: "+", subtract: "−", multiply: "×", divide: "÷", exp: "^", greater: ">" };
const $ = (id) => document.getElementById(id);
const reports = new Map();
let data, visible = [], selected = -1;

function element(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(options)) {
    if (key === "class") node.className = value;
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

function format(value) {
  if (typeof value !== "number") return String(value);
  const digits = Math.abs(value) >= 1 || value === 0 ? { maximumFractionDigits: 5 } : { maximumSignificantDigits: 5 };
  return value.toLocaleString("en-US", digits).replace("-", "−");
}

async function load(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

function report(index) {
  const file = Math.floor(index / data.perFile);
  if (!reports.has(file)) {
    const request = load(`data/reports-${file}.json`);
    request.catch(() => reports.delete(file));
    reports.set(file, request);
  }
  return reports.get(file).then((rows) => rows[index % data.perFile]);
}

function describeStep(step, steps) {
  const args = step.args.map((arg) => {
    const reference = /^#(\d+)$/.exec(arg);
    const value = reference && steps[reference[1]]?.value;
    if (value !== undefined && value !== null) return format(value);
    return arg.replace(/^const_m1$/, "−1").replace(/^const_/, "");
  });
  if (step.op in SYMBOLS) return `${args[0]} ${SYMBOLS[step.op]} ${args[1]}`;
  if (step.op.startsWith("table_")) return `${step.op.slice(6)} of “${args[0]}”`;
  return `${step.op}(${args.join(", ")})`;
}

function stepList(steps) {
  return element("ol", { class: "steps" }, ...steps.map((step, index) => {
    let result = "";
    if ("value" in step) result = ` = ${format(step.value)}`;
    else if ("error" in step) result = " (this step failed)";
    return element("li", {}, element("span", {}, `#${index}`), element("span", {}, describeStep(step, steps) + result));
  }));
}

function modelCard(name, prediction) {
  const correct = prediction.outcome === "correct";
  const card = element("section", { class: "answer" },
    element("header", {}, element("h3", {}, name),
      element("span", { class: `status ${correct ? "good" : "bad"}` }, `${correct ? "✓" : "✗"} ${OUTCOMES[prediction.outcome]}`)));
  if (prediction.steps) card.append(stepList(prediction.steps));
  card.append(element("code", { class: "program" }, prediction.program || "(no program)"));
  const last = prediction.steps?.at(-1);
  card.append(element("dl", {},
    element("dt", {}, "Program result"), element("dd", { class: "result" }, last && "value" in last ? format(last.value) : "none"),
    element("dt", {}, "Answer the model wrote"), element("dd", {}, prediction.written || "none")));
  return card;
}

function reportView(row) {
  const evidence = new Set(row.evidence);
  const text = (lines, offset) => lines.flatMap((line, index) => {
    if (line.trim().length < 2) return [];
    const highlighted = evidence.has(`text_${index + offset}`);
    return [element("p", { class: "text" }, highlighted ? element("mark", {}, line) : line)];
  });
  const cells = (cellsInRow, header) => cellsInRow.map((cell, index) =>
    element(header || index === 0 ? "th" : "td", header || index === 0 ? { scope: header ? "col" : "row" } : {}, cell));
  const [head, ...body] = row.table;
  const rowClass = (index) => (evidence.has(`table_${index}`) ? { class: "evidence" } : {});
  const table = element("table", {},
    element("thead", {}, element("tr", rowClass(0), ...cells(head, true))),
    element("tbody", {}, ...body.map((line, index) => element("tr", rowClass(index + 1), ...cells(line, false)))));
  return element("section", { class: "report" },
    element("h3", {}, "Report"),
    element("p", { class: "hint" }, "Highlighted parts contain the figures needed for the answer."),
    ...text(row.before, 0),
    element("div", { class: "scroll", tabindex: "0", role: "region", "aria-label": "Report table" }, table),
    ...text(row.after, row.before.length));
}

async function show(index, { focus = false } = {}) {
  selected = index;
  const [id, question] = data.questions[index];
  for (const button of $("list").querySelectorAll("button")) {
    button.setAttribute("aria-current", String(Number(button.dataset.index) === index));
  }
  // Scroll only the list. scrollIntoView would also move the page.
  const list = $("list").getBoundingClientRect();
  const current = $("list").querySelector('[aria-current="true"]')?.getBoundingClientRect();
  if (current && (current.top < list.top || current.bottom > list.bottom)) {
    $("list").scrollTop += current.top - list.top - (list.height - current.height) / 2;
  }
  history.replaceState(null, "", `#${encodeURIComponent(id)}`);
  let row;
  try {
    row = await report(index);
  } catch {
    if (selected === index) $("detail").replaceChildren(element("p", { class: "empty" }, "This report could not be loaded. Select the question again to retry."));
    return;
  }
  if (selected !== index) return;
  $("detail").replaceChildren(
    element("h2", {}, question), element("p", { class: "source" }, `Source: ${id}`),
    element("div", { class: "models" }, ...row.predictions.map((prediction, model) => modelCard(data.models[model], prediction))),
    element("section", { class: "answer reference" },
      element("header", {}, element("h3", {}, "Reference solution"), element("strong", {}, format(row.answer))),
      stepList(row.steps)),
    reportView(row));
  if (focus) {
    $("detail").focus({ preventScroll: true });
    const target = matchMedia("(max-width: 860px)").matches ? $("detail") : document.querySelector(".layout");
    if (target.getBoundingClientRect().top < 0 || target === $("detail")) target.scrollIntoView();
  }
}

function matches([, question, outcomes], words, filter) {
  const right = outcomes.map((outcome) => outcome === "correct");
  const wanted = filter === "all" || (filter === "both" && right[0] && right[1]) ||
    (filter === "none" && !right[0] && !right[1]) || (/^[01]$/.test(filter) && right[filter] && !right[1 - filter]);
  return wanted && words.every((word) => question.toLowerCase().includes(word));
}

function refresh() {
  const words = $("search").value.toLowerCase().split(/\s+/).filter(Boolean);
  visible = data.questions.map((_, index) => index).filter((index) => matches(data.questions[index], words, $("filter").value));
  $("count").textContent = `${visible.length.toLocaleString("en-US")} question${visible.length === 1 ? "" : "s"}`;
  $("random").disabled = !visible.length;
  $("list").replaceChildren(...visible.map((index) => {
    const [, question, outcomes] = data.questions[index];
    const marks = data.models.map((name, model) => `${name} ${outcomes[model] === "correct" ? "✓" : "✗"}`).join(" · ");
    return element("li", {}, element("button", { type: "button", "data-index": index, "aria-current": String(index === selected) },
      question, element("small", {}, marks)));
  }));
  if (!visible.length) $("list").append(element("li", {}, element("p", { class: "empty", style: "padding:16px" }, "No questions match. Try fewer words or another filter.")));
}

function fromAddress() {
  let id = "";
  try { id = decodeURIComponent(location.hash.slice(1)); } catch { /* ignore a malformed address */ }
  return data.questions.findIndex((question) => question[0] === id);
}

async function start() {
  try {
    data = await load("data/index.json");
  } catch {
    $("detail").replaceChildren(element("p", { class: "empty" }, "The demo data could not be loaded. Open this page through a web server, for example: python -m http.server -d docs"));
    return;
  }
  refresh();
  show(Math.max(fromAddress(), 0));
  $("search").addEventListener("input", refresh);
  $("filter").addEventListener("change", refresh);
  $("list").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (button) show(Number(button.dataset.index), { focus: true });
  });
  $("random").addEventListener("click", () => show(visible[Math.floor(Math.random() * visible.length)], { focus: true }));
  addEventListener("hashchange", () => { const index = fromAddress(); if (index >= 0) show(index); });
}

start();
