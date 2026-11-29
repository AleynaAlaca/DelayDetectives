/* DelayDetectives — website logic (design version).
 *
 * The page is served from the project folder so that it can read the lists in model/:
 *     python -m http.server 8000        (in the project folder)
 *     http://localhost:8000/web/
 *
 * The model is NOT connected yet. Until CONFIG.API_URL is set, results come from
 * samplePrediction() below, which returns made-up numbers in the same shape as
 * src/predict.py: {expected_delay_min, delay_probability, risk, arrival_time}.
 */
"use strict";

const CONFIG = {
  // Address of the prediction service, for example "/api/predict". null = sample numbers.
  API_URL: null,
  DATA_DIR: "../model",

  // Risk levels: thresholds from src/predict.py, measured rates from results/phase8_risk_levels.csv.
  RISK_LEVELS: [
    { key: "low", name: "Low risk", range: "below 17%", from: 0, share: 0.612, delayed: 0.113 },
    { key: "medium", name: "Medium risk", range: "17% to 30%", from: 0.17, share: 0.251, delayed: 0.216 },
    { key: "high", name: "High risk", range: "30% and above", from: 0.30, share: 0.137, delayed: 0.354 },
  ],
  AVERAGE_DELAYED: 0.172,
  METER_MAX: 0.60,

  // Numbers from the Phase 7 and Phase 8 reports. Update here if the final model changes.
  FACTS: [
    { label: "Flights learned from", value: "5.7 million", note: "every usable US domestic flight of 2015" },
    { label: "Typical error", value: "17.7 min", note: "always guessing “5 min early” gives 18.8 min" },
    { label: "Ranking quality (ROC-AUC)", value: "0.68", note: "0.5 is a coin flip, 1.0 is perfect" },
    { label: "Coverage", value: "4,657 routes", note: "13 airlines, 322 airports" },
  ],

  EXAMPLES: [
    { airline: "AA", origin: "JFK", destination: "LAX", month: 12, day: 23, time: "19:00" },
    { airline: "DL", origin: "ATL", destination: "LGA", month: 6, day: 26, time: "19:00" },
    { airline: "WN", origin: "PHL", destination: "MCO", month: 10, day: 14, time: "07:00" },
  ],
};

const data = { airlines: [], airports: new Map(), airlineRoutes: new Map(), routes: new Map() };
const $ = (id) => document.getElementById(id);

/* ---------- Small helpers ---------- */

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function parseCsv(text) {
  const rows = [];
  let row = [], cell = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\n") { row.push(cell); rows.push(row); row = []; cell = ""; }
    else if (ch !== "\r") cell += ch;
  }
  if (cell !== "" || row.length) { row.push(cell); rows.push(row); }
  const header = rows.shift();
  return rows.filter((r) => r.length === header.length)
             .map((r) => Object.fromEntries(header.map((name, i) => [name, r[i]])));
}

async function loadCsv(name) {
  const response = await fetch(CONFIG.DATA_DIR + "/" + name);
  if (!response.ok) throw new Error(name + " could not be loaded");
  return parseCsv(await response.text());
}

function toIsoDate(date) {
  const pad = (n) => String(n).padStart(2, "0");
  return date.getFullYear() + "-" + pad(date.getMonth() + 1) + "-" + pad(date.getDate());
}

function parseIsoDate(text) {
  const [year, month, day] = text.split("-").map(Number);
  return new Date(year, month - 1, day);
}

function clock(minutes) {
  const pad = (n) => String(n).padStart(2, "0");
  return pad(Math.floor(minutes / 60)) + ":" + pad(minutes % 60);
}

function hhmmToMinutes(hhmm) { return (Math.floor(hhmm / 100) * 60 + (hhmm % 100)) % 1440; }

function duration(minutes) {
  const hours = Math.floor(minutes / 60), rest = Math.round(minutes % 60);
  return hours ? hours + " h " + rest + " min" : rest + " min";
}

function percent(share) { return Math.round(share * 100) + "%"; }

function riskFor(probability) {
  let level = CONFIG.RISK_LEVELS[0];
  for (const candidate of CONFIG.RISK_LEVELS) if (probability >= candidate.from) level = candidate;
  return level;
}

/* ---------- Airport combobox ---------- */

class Combo {
  constructor(root, onChange) {
    this.input = root.querySelector("input");
    this.list = root.querySelector("ul");
    this.onChange = onChange;
    this.options = [];
    this.shown = [];
    this.value = null;
    this.active = -1;

    this.input.addEventListener("focus", () => { this.input.select(); this.open(""); });
    this.input.addEventListener("input", () => this.open(this.input.value));
    this.input.addEventListener("keydown", (event) => this.onKey(event));
    this.input.addEventListener("blur", () => this.resolve());
    this.list.addEventListener("mousedown", (event) => {
      const item = event.target.closest("li[data-code]");
      event.preventDefault();
      if (item) { this.set(item.dataset.code); this.close(); }
    });
  }

  label(option) { return option.code + " — " + option.city + ", " + option.state; }

  setOptions(options, placeholder) {
    this.options = options;
    this.input.disabled = options.length === 0;
    this.input.placeholder = placeholder;
    if (this.value && !options.some((o) => o.code === this.value)) this.set(null);
  }

  set(code, silent) {
    const option = this.options.find((o) => o.code === code) || null;
    const changed = (option ? option.code : null) !== this.value;
    this.value = option ? option.code : null;
    this.input.value = option ? this.label(option) : "";
    if (changed && !silent) this.onChange(this.value);
  }

  matches(query) {
    const q = query.trim().toLowerCase();
    if (!q) return this.options;
    const scored = [];
    for (const o of this.options) {
      const code = o.code.toLowerCase(), city = o.city.toLowerCase();
      let score = -1;
      if (code.startsWith(q)) score = 0;
      else if (city.startsWith(q)) score = 1;
      else if ((city + " " + o.name + " " + o.state).toLowerCase().includes(q)) score = 2;
      if (score >= 0) scored.push([score, o]);
    }
    return scored.sort((a, b) => a[0] - b[0]).map((pair) => pair[1]);
  }

  open(query) {
    if (this.input.disabled) return;
    this.shown = this.matches(query);
    this.active = query.trim() && this.shown.length ? 0 : -1;
    this.render();
    this.list.hidden = false;
    this.input.setAttribute("aria-expanded", "true");
  }

  close() {
    this.list.hidden = true;
    this.active = -1;
    this.input.setAttribute("aria-expanded", "false");
    this.input.removeAttribute("aria-activedescendant");
  }

  render() {
    if (this.shown.length === 0) {
      this.list.innerHTML = '<li class="none">No airport matches. The airline may not fly there.</li>';
      return;
    }
    this.list.innerHTML = this.shown.map((o, i) =>
      '<li role="option" id="' + this.list.id + "-" + i + '" data-code="' + o.code + '"' +
      ' aria-selected="' + (o.code === this.value) + '"' + (i === this.active ? ' class="active"' : "") + ">" +
      '<span class="code">' + o.code + "</span>" +
      '<span class="place">' + escapeHtml(o.city + ", " + o.state) + "</span>" +
      '<span class="apname">' + escapeHtml(o.name) + "</span></li>").join("");
    if (this.active >= 0) {
      const item = this.list.children[this.active];
      this.input.setAttribute("aria-activedescendant", item.id);
      item.scrollIntoView({ block: "nearest" });
    }
  }

  onKey(event) {
    const isOpen = !this.list.hidden;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!isOpen) { this.open(""); return; }
      if (!this.shown.length) return;
      const step = event.key === "ArrowDown" ? 1 : -1;
      this.active = (this.active + step + this.shown.length) % this.shown.length;
      this.render();
    } else if (event.key === "Enter" && isOpen) {
      event.preventDefault();
      if (this.active >= 0) { this.set(this.shown[this.active].code); this.close(); }
    } else if (event.key === "Escape" && isOpen) {
      event.preventDefault();
      this.set(this.value, true);
      this.close();
    }
  }

  /* On leaving the field: keep the choice, take the best match, or clear. */
  resolve() {
    const text = this.input.value.trim();
    const current = this.options.find((o) => o.code === this.value);
    if (!text) this.set(null);
    else if (!current || text !== this.label(current)) {
      const exact = this.options.find((o) => o.code === text.toUpperCase());
      const best = exact || this.matches(text)[0];
      this.set(best ? best.code : this.value, !best);
      if (!best) this.input.value = current ? this.label(current) : "";
    }
    this.close();
  }
}

/* ---------- Form ---------- */

let originCombo, destinationCombo;

function airportOptions(codes) {
  return [...codes].map((code) => data.airports.get(code) || { code, name: code, city: code, state: "" })
                   .sort((a, b) => a.city.localeCompare(b.city) || a.code.localeCompare(b.code));
}

function refreshOrigins() {
  const origins = data.airlineRoutes.get($("airline").value);
  if (origins) originCombo.setOptions(airportOptions(origins.keys()), "City or airport code");
  else { originCombo.setOptions([], "Airline first"); originCombo.set(null, true); originCombo.value = null; }
  refreshDestinations();
}

function refreshDestinations() {
  const origins = data.airlineRoutes.get($("airline").value);
  const destinations = origins && originCombo.value ? origins.get(originCombo.value) : null;
  if (destinations) destinationCombo.setOptions(airportOptions(destinations), "City or airport code");
  else {
    destinationCombo.setOptions([], "Origin first");
    destinationCombo.input.value = "";
    destinationCombo.value = null;
  }
  refreshSwap();
}

function refreshSwap() {
  const origins = data.airlineRoutes.get($("airline").value);
  const back = origins && destinationCombo.value ? origins.get(destinationCombo.value) : null;
  $("swap").disabled = !(back && originCombo.value && back.has(originCombo.value));
}

function swapAirports() {
  const from = originCombo.value, to = destinationCombo.value;
  originCombo.set(to, true);
  refreshDestinations();
  destinationCombo.set(from, true);
  refreshSwap();
}

function setError(field, message) {
  const input = $(field), note = $(field + "-error");
  input.setAttribute("aria-invalid", message ? "true" : "false");
  note.textContent = message || "";
  note.hidden = !message;
  if (message) input.setAttribute("aria-describedby", field + "-error");
  else input.removeAttribute("aria-describedby");
}

function readForm() {
  const flight = {
    airline: $("airline").value,
    origin: originCombo.value,
    destination: destinationCombo.value,
    date: $("date").value,
    time: $("time").value,
  };
  const problems = {
    airline: flight.airline ? "" : "Choose an airline.",
    origin: flight.origin ? "" : "Choose a departure airport.",
    destination: flight.destination ? "" : "Choose an arrival airport.",
    date: flight.date ? "" : "Choose a date.",
    time: /^\d\d:\d\d/.test(flight.time) ? "" : "Enter the scheduled departure time.",
  };
  let first = null;
  for (const [field, message] of Object.entries(problems)) {
    setError(field, message);
    if (message && !first) first = field;
  }
  if (first) { $(first).focus(); return null; }
  flight.departure_time = Number(flight.time.slice(0, 2)) * 100 + Number(flight.time.slice(3, 5));
  return flight;
}

function fillForm(example) {
  const today = new Date();
  let date = new Date(today.getFullYear(), example.month - 1, example.day);
  if (date <= today) date = new Date(today.getFullYear() + 1, example.month - 1, example.day);
  $("airline").value = example.airline;
  refreshOrigins();
  originCombo.set(example.origin, true);
  refreshDestinations();
  destinationCombo.set(example.destination, true);
  refreshSwap();
  $("date").value = toIsoDate(date);
  $("time").value = example.time;
}

/* ---------- Prediction ---------- */

async function getPrediction(flight) {
  if (!CONFIG.API_URL) return samplePrediction(flight);
  const response = await fetch(CONFIG.API_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      airline: flight.airline, origin: flight.origin, destination: flight.destination,
      date: flight.date, departure_time: flight.departure_time,
    }),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || "The prediction service did not answer. Please try again.");
  return body;
}

/* PLACEHOLDER — made-up numbers so that the design can be seen in every state.
   Delete this function when CONFIG.API_URL points to the real model. */
async function samplePrediction(flight) {
  await new Promise((done) => setTimeout(done, 450));
  const date = parseIsoDate(flight.date);
  const month = date.getMonth() + 1, hour = Math.floor(flight.departure_time / 100);
  let probability = 0.15;
  probability += hour >= 17 ? 0.10 : hour >= 12 ? 0.05 : hour < 9 ? -0.06 : 0;
  probability += [6, 7, 12].includes(month) ? 0.07 : [9, 10, 11].includes(month) ? -0.05 : 0;
  probability += month === 12 && date.getDate() >= 20 ? 0.14 : 0;
  probability += ["NK", "F9"].includes(flight.airline) ? 0.06 : ["HA", "AS", "DL"].includes(flight.airline) ? -0.03 : 0;
  probability = Math.min(0.6, Math.max(0.03, probability));
  const route = data.routes.get(flight.origin + "_" + flight.destination);
  const arrival = (hhmmToMinutes(flight.departure_time) + (route ? route.offset : 0)) % 1440;
  return {
    expected_delay_min: Math.round((-14 + 55 * probability) * 10) / 10,
    delay_probability: Math.round(probability * 1000) / 1000,
    risk: riskFor(probability).key,
    arrival_time: Math.floor(arrival / 60) * 100 + (arrival % 60),
  };
}

/* ---------- Result ---------- */

function boardHtml(flight, arrivalMinutes, nextDay) {
  return '<div class="board">' +
    "<div><span>Flight</span><b>" + escapeHtml(flight.airline) + "</b></div>" +
    "<div><span>From</span><b>" + escapeHtml(flight.origin) + "</b></div>" +
    "<div><span>To</span><b>" + escapeHtml(flight.destination) + "</b></div>" +
    "<div><span>Dep</span><b>" + clock(hhmmToMinutes(flight.departure_time)) + "</b></div>" +
    "<div><span>Arr</span><b>" + clock(arrivalMinutes) + (nextDay ? "<sup>+1</sup>" : "") + "</b></div>" +
    "</div>";
}

function delayText(minutes) {
  const rounded = Math.round(Math.abs(minutes));
  if (rounded < 3) return "About on time";
  return "About " + rounded + " min " + (minutes < 0 ? "early" : "late");
}

function chanceText(probability) {
  if (probability < 0.05) return "Under <b>5%</b> chance";
  return "About <b>" + Math.round(probability * 20) * 5 + "%</b> chance";
}

function showLoading() {
  const card = $("result");
  card.removeAttribute("data-risk");
  card.innerHTML = '<div class="skeleton" aria-label="Checking the flight">' +
    '<div class="sk-board"></div><div class="sk-title"></div><div class="sk-line"></div><div class="sk-tiles"></div></div>';
}

function showError(message) {
  const card = $("result");
  card.removeAttribute("data-risk");
  card.innerHTML = '<div class="result-error"><h2>This flight could not be checked</h2><p>' + escapeHtml(message) + "</p></div>";
}

function showResult(flight, prediction) {
  const card = $("result");
  const probability = prediction.delay_probability;
  const level = CONFIG.RISK_LEVELS.find((l) => l.key === prediction.risk) || riskFor(probability);
  const route = data.routes.get(flight.origin + "_" + flight.destination);
  const from = data.airports.get(flight.origin), to = data.airports.get(flight.destination);
  const airline = data.airlines.find((a) => a.code === flight.airline);
  const departure = hhmmToMinutes(flight.departure_time), arrival = hhmmToMinutes(prediction.arrival_time);
  const dateText = parseIsoDate(flight.date).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric" });

  const max = CONFIG.METER_MAX;
  const [low, medium, high] = CONFIG.RISK_LEVELS;
  const segment = (l, size) => '<i class="seg-' + l.key + (l.key === level.key ? " on" : "") + '" style="flex:' + Math.round(size * 1000) + '"></i>';
  const tick = (value, label) => '<span style="left:' + (value / max) * 100 + '%">' + label + "</span>";

  const notes = [];
  if (!CONFIG.API_URL) notes.push('<span class="demo-tag">Demo</span>Sample numbers. The model is not connected to this page yet.');
  if (route && route.flights < 200) notes.push("Only " + route.flights.toLocaleString("en-US") + " flights flew this route in 2015, so this estimate is less certain.");
  notes.push("Based on 2015 flight patterns. Weather and same-day problems cannot be known in advance.");

  card.dataset.risk = level.key;
  card.innerHTML =
    boardHtml(flight, arrival, arrival < departure) +
    '<p class="board-date">' + escapeHtml(dateText + " · " + (airline ? airline.name : flight.airline)) +
      (from && to ? escapeHtml(" · " + from.city + " → " + to.city) : "") + "</p>" +
    '<div class="verdict"><h2 class="verdict-level">' + level.name + "</h2>" +
      '<p class="verdict-text">' + chanceText(probability) + " of arriving more than 15 minutes late.</p></div>" +
    '<div class="meter" role="img" aria-label="Delay chance ' + percent(probability) + ", " + level.name.toLowerCase() + '">' +
      '<div class="meter-track">' + segment(low, medium.from) + segment(medium, high.from - medium.from) + segment(high, max - high.from) +
        '<b class="meter-marker" style="left:0%"></b></div>' +
      '<div class="meter-scale">' + tick(0, "0%") + tick(medium.from, percent(medium.from)) + tick(high.from, percent(high.from)) + tick(max, percent(max) + "+") + "</div>" +
    "</div>" +
    '<dl class="stats">' +
      '<div class="stat"><dt>Expected arrival</dt><dd>' + delayText(prediction.expected_delay_min) + "<small>the typical outcome for flights like this</small></dd></div>" +
      '<div class="stat"><dt>Scheduled arrival</dt><dd>' + clock(arrival) + (arrival < departure ? " next day" : "") +
        "<small>estimated, local time at " + escapeHtml(flight.destination) + "</small></dd></div>" +
      (route ? '<div class="stat"><dt>Route</dt><dd>' + Math.round(route.distance).toLocaleString("en-US") + " mi<small>" +
        duration(route.scheduled) + " scheduled</small></dd></div>" : "") +
    "</dl>" +
    '<p class="context">In testing, <b>' + percent(level.delayed) + "</b> of flights rated " + level.name.toLowerCase() +
      " really arrived more than 15 minutes late. The average for all flights was " + percent(CONFIG.AVERAGE_DELAYED) + ".</p>" +
    '<ul class="notes">' + notes.map((note) => "<li>" + note + "</li>").join("") + "</ul>";

  const marker = card.querySelector(".meter-marker");
  requestAnimationFrame(() => requestAnimationFrame(() => {
    marker.style.left = (Math.min(probability, max) / max) * 100 + "%";
  }));
}

async function onSubmit(event) {
  event.preventDefault();
  const flight = readForm();
  if (!flight) return;
  const button = $("submit");
  button.setAttribute("aria-busy", "true");
  button.disabled = true;
  showLoading();
  try {
    showResult(flight, await getPrediction(flight));
  } catch (error) {
    showError(error.message);
  } finally {
    button.removeAttribute("aria-busy");
    button.disabled = false;
  }
  if (window.matchMedia("(max-width: 880px)").matches) $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---------- Static sections ---------- */

function renderLevels() {
  $("levels").innerHTML = CONFIG.RISK_LEVELS.map((level) =>
    '<article class="level" data-risk="' + level.key + '"><h3>' + level.name + "</h3>" +
    '<p class="range">' + level.range + " chance of a delay</p>" +
    '<p class="big">' + percent(level.delayed) + "</p>" +
    '<p class="big-label">really arrived more than 15 min late</p>' +
    '<p class="share">' + percent(level.share) + " of all flights get this level</p></article>").join("");
}

function renderFacts() {
  $("facts").innerHTML = CONFIG.FACTS.map((fact) =>
    "<div><dt>" + escapeHtml(fact.label) + "</dt><dd>" + escapeHtml(fact.value) +
    "<small>" + escapeHtml(fact.note) + "</small></dd></div>").join("");
}

function renderExamples() {
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  $("examples").innerHTML = CONFIG.EXAMPLES.map((e, i) =>
    '<button type="button" class="chip" data-example="' + i + '">' + e.airline + " " + e.origin + "→" + e.destination +
    " · " + e.day + " " + months[e.month - 1] + " " + e.time + "</button>").join("");
  $("examples").addEventListener("click", (event) => {
    const chip = event.target.closest("[data-example]");
    if (!chip) return;
    fillForm(CONFIG.EXAMPLES[Number(chip.dataset.example)]);
    $("flight-form").requestSubmit();
  });
}

/* ---------- Start ---------- */

async function start() {
  renderLevels();
  renderFacts();

  originCombo = new Combo($("origin-combo"), () => { setError("origin", ""); refreshDestinations(); });
  destinationCombo = new Combo($("destination-combo"), () => { setError("destination", ""); refreshSwap(); });

  const soon = new Date();
  soon.setDate(soon.getDate() + 14);
  $("date").value = toIsoDate(soon);

  try {
    const [airlines, airports, pairs, routes] = await Promise.all([
      loadCsv("airline_list.csv"), loadCsv("airport_list.csv"), loadCsv("airline_routes.csv"), loadCsv("route_table.csv"),
    ]);
    data.airlines = airlines.map((a) => ({ code: a.IATA_CODE, name: a.AIRLINE.replace(/ (Inc|Co)\.$/, "") }))
                            .sort((a, b) => a.name.localeCompare(b.name));
    for (const a of airports) data.airports.set(a.IATA_CODE, { code: a.IATA_CODE, name: a.AIRPORT, city: a.CITY, state: a.STATE });
    for (const p of pairs) {
      if (!data.airlineRoutes.has(p.AIRLINE)) data.airlineRoutes.set(p.AIRLINE, new Map());
      const origins = data.airlineRoutes.get(p.AIRLINE);
      if (!origins.has(p.ORIGIN_AIRPORT)) origins.set(p.ORIGIN_AIRPORT, new Set());
      origins.get(p.ORIGIN_AIRPORT).add(p.DESTINATION_AIRPORT);
    }
    for (const r of routes) {
      data.routes.set(r.ORIGIN_AIRPORT + "_" + r.DESTINATION_AIRPORT, {
        distance: Number(r.DISTANCE), scheduled: Number(r.SCHEDULED_TIME), offset: Number(r.ARR_OFFSET), flights: Number(r.FLIGHTS),
      });
    }
  } catch (error) {
    $("airline").innerHTML = '<option value="">Lists not available</option>';
    showError("The airline and airport lists could not be loaded. Start a local server in the project folder " +
              "(python -m http.server 8000) and open http://localhost:8000/web/.");
    return;
  }

  const airline = $("airline");
  airline.innerHTML = '<option value="">Choose an airline</option>' +
    data.airlines.map((a) => '<option value="' + a.code + '">' + escapeHtml(a.name) + " (" + a.code + ")</option>").join("");
  airline.disabled = false;
  airline.addEventListener("change", () => { setError("airline", ""); refreshOrigins(); });
  $("swap").addEventListener("click", swapAirports);
  $("date").addEventListener("input", () => setError("date", ""));
  $("time").addEventListener("input", () => setError("time", ""));
  $("flight-form").addEventListener("submit", onSubmit);
  renderExamples();
}

start();
