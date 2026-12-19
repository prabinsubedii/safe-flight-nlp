const byId = (id) => document.getElementById(id);
const formatMap = "format_world_01";
const mapNames = { ridge_survey: "Ridge survey", split_valley: "Split valley", [formatMap]: "Three-tower map" };
const methods = { rules: "Rules", learned: "Logistic regression v1", fields: "Logistic regression v2", checker: "Candidate route" };
const examples = {
  detour: ["ridge_survey", "Inspect tower A, tower B and tower C and return home.", ""],
  distance: ["ridge_survey", "Inspect tower A, tower B and tower C and return home.", "12"],
  wording: [formatMap, "Can you inspect tower A and tower B and come home?", ""],
  fields: [formatMap, "Tower B is a waypoint label only. Please inspect tower A and return home with a reserve of 8 battery units.", ""],
  ambiguous: [formatMap, "Inspect the two towers.", ""],
  unreachable: ["split_valley", "Inspect tower B and return home.", ""],
  reserve: [formatMap, "Inspect tower A and tower B and return with at least 12 battery units remaining.", ""],
  unsafe: [formatMap, "Inspect tower A and do not return home.", ""],
};
const checkNames = {
  route_shape: "Route format",
  starts_at_home: "Starts at home",
  returns_home: "Returns home",
  within_bounds: "Stays on the map",
  avoids_restricted_cells: "Avoids restricted cells",
  adjacent_moves: "Adjacent moves",
  visits_requested_targets: "Visits all targets",
  preserves_reserve: "Keeps battery reserve",
  within_distance_limit: "Meets distance limit",
};
let scenarios = [];
let checkerScenario = formatMap;
let view = "mission";
let busy = false;
let results = {};
let selected = "";
let replay = null;
let timer = null;
const humanize = (value) => value.replaceAll("_", " ");

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function svgNode(tag, attributes = {}, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

function currentScenario() {
  const id = view === "checker" ? checkerScenario : byId("scenario").value;
  return scenarios.find((scenario) => scenario.id === id);
}

function targetName(scenario, id) {
  return scenario.targets.find((target) => target.id === id)?.name || id;
}

function drawMap(scenario, { route = [], targets = [], step = 0, inspected = [], failed = false } = {}) {
  const size = 32;
  const left = 28;
  const top = 12;
  const center = ([x, y]) => [left + (x + .5) * size, top + (scenario.height - y - .5) * size];
  const points = (cells) => cells.map((cell) => center(cell).join(",")).join(" ");
  const svg = svgNode("svg", {
    viewBox: `0 0 ${scenario.width * size + left * 2} ${scenario.height * size + top + 28}`,
    role: "img",
    "aria-label": `${scenario.width} by ${scenario.height} inspection grid. Home at ${scenario.home.join(", ")}. ${route.length ? "Route shown." : "No route shown."}`,
  });
  const defs = svgNode("defs");
  const pattern = svgNode("pattern", { id: "restricted-pattern", patternUnits: "userSpaceOnUse", width: 8, height: 8 });
  pattern.append(
    svgNode("rect", { width: 8, height: 8, class: "pattern-background" }),
    svgNode("path", { d: "M-2,2 L2,-2 M0,8 L8,0 M6,10 L10,6", class: "hatch" }),
  );
  defs.append(pattern);
  svg.append(defs);

  for (let y = 0; y < scenario.height; y++) {
    for (let x = 0; x < scenario.width; x++) {
      const [cx, cy] = center([x, y]);
      const blocked = scenario.restricted_zones.some((zone) => (
        x >= zone.min[0] && x <= zone.max[0] && y >= zone.min[1] && y <= zone.max[1]
      ));
      svg.append(svgNode("rect", {
        x: cx - size / 2, y: cy - size / 2, width: size, height: size,
        class: blocked ? "grid-cell restricted-cell" : "grid-cell",
      }));
    }
    svg.append(svgNode("text", { x: 14, y: center([0, y])[1] + 4, class: "axis" }, y));
  }
  for (let x = 0; x < scenario.width; x++) {
    svg.append(svgNode("text", {
      x: center([x, 0])[0], y: top + scenario.height * size + 18, class: "axis",
    }, x));
  }

  if (route.length) {
    svg.append(svgNode("polyline", { points: points(route), class: failed ? "route failed" : "route" }));
    if (!failed && step > 0) {
      svg.append(svgNode("polyline", { points: points(route.slice(0, step + 1)), class: "active-route" }));
    }
  }
  for (const target of scenario.targets) {
    const [cx, cy] = center(target.position);
    let mark = "target";
    if (targets.includes(target.id)) mark += " selected";
    if (inspected.includes(target.id)) mark += " inspected";
    const circle = svgNode("circle", { cx, cy, r: 11, class: mark });
    circle.append(svgNode("title", {}, `${target.name} at ${target.position.join(", ")}`));
    svg.append(circle, svgNode("text", { x: cx, y: cy, class: "map-label" }, target.name.split(" ").at(-1)));
  }
  const [hx, hy] = center(scenario.home);
  svg.append(
    svgNode("rect", { x: hx - 10, y: hy - 10, width: 20, height: 20, rx: 3, class: "home-marker" }),
    svgNode("text", { x: hx, y: hy, class: "map-label home-label" }, "H"),
  );
  if (route.length && !failed) {
    const [cx, cy] = center(route[step]);
    svg.append(svgNode("circle", { cx, cy, r: 14, class: "position" }));
  }
  byId("map").replaceChildren(svg);
  byId("route-key").hidden = !route.length;
  byId("route-key").firstElementChild.classList.toggle("failed", failed);
  byId("route-label").textContent = view === "checker" ? (failed ? "Failed candidate" : "Checked candidate") : "Planned route";
}

function stopPlayback() {
  clearInterval(timer);
  timer = null;
  byId("play").textContent = "Play";
}

function drawBattery(trace, step, reserve, available) {
  const width = 520;
  const height = 110;
  const inset = 26;
  const floor = Math.min(0, ...trace.map((entry) => entry.battery_remaining));
  const ceiling = Math.max(1, available, reserve);
  const x = (index) => inset + index * (width - inset * 2) / Math.max(1, trace.length - 1);
  const y = (battery) => 14 + (ceiling - battery) * 70 / (ceiling - floor);
  const svg = svgNode("svg", {
    viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": `Battery units by move. ${trace[step].battery_remaining} remaining at move ${step}. Reserve ${reserve}.`,
  });
  svg.append(
    svgNode("line", { x1: inset, y1: y(reserve), x2: width - inset, y2: y(reserve), class: "reserve-line" }),
    svgNode("text", { x: 13, y: y(reserve) + 3, class: "axis" }, reserve),
    svgNode("text", { x: inset, y: 102, class: "axis" }, "0"),
    svgNode("text", { x: width - inset * 2, y: 102, class: "axis" }, `Move ${trace.length - 1}`),
    svgNode("polyline", {
      points: trace.map((entry, index) => `${x(index)},${y(entry.battery_remaining)}`).join(" "),
      class: "chart-line",
    }),
    svgNode("circle", { cx: x(step), cy: y(trace[step].battery_remaining), r: 5, class: "chart-marker" }),
  );
  byId("battery-chart").replaceChildren(svg);
}

function showStep(index) {
  if (!replay) return;
  const { scenario, trace, route, mission } = replay;
  const step = Math.min(trace.length - 1, Math.max(0, index));
  const entry = trace[step];
  const inspected = trace.slice(0, step + 1).flatMap((item) => item.inspected);
  const names = entry.inspected.map((id) => targetName(scenario, id)).join(", ");
  byId("step").value = step;
  byId("step-detail").textContent = `Move ${step}/${trace.length - 1} · ${entry.battery_remaining} units left${names ? ` · Inspected ${names}` : ""}`;
  byId("previous").disabled = step === 0;
  byId("next").disabled = step === trace.length - 1;
  drawMap(scenario, { route, targets: mission.target_ids, step, inspected });
  drawBattery(trace, step, mission.minimum_battery_reserve, scenario.battery.available);
  if (step === trace.length - 1) stopPlayback();
}

function renderRoute(scenario, mission, route, safety) {
  stopPlayback();
  replay = null;
  const trace = safety.battery_trace || [];
  byId("playback").hidden = !safety.passed || !route.length || !trace.length;
  if (byId("playback").hidden) {
    drawMap(scenario, { route, targets: mission?.target_ids || [], failed: safety.passed === false });
    return;
  }
  replay = { scenario, mission, route, trace };
  byId("step").max = trace.length - 1;
  byId("play").disabled = trace.length < 2;
  showStep(0);
}

function updateMap() {
  const scenario = currentScenario();
  if (!scenario) return;
  byId("map-name").textContent = mapNames[scenario.id] || humanize(scenario.id);
  const { available, minimum_reserve } = scenario.battery;
  byId("policy").textContent = `Start with ${available} battery units and keep at least ${minimum_reserve}. A move uses one unit, and an inspection uses two.`;
  byId("targets").replaceChildren(...scenario.targets.map((target) => (
    node("li", `${target.name} · [${target.position.join(", ")}]`)
  )));
  drawMap(scenario);
}

function clearResult() {
  stopPlayback();
  replay = null;
  results = {};
  selected = "";
  byId("playback").hidden = true;
  byId("details").hidden = true;
  byId("error").hidden = true;
  byId("comparison").replaceChildren();
  byId("status").textContent = view === "checker" ? "Choose a candidate route and run the checker." : "Run an example to see the results.";
  updateMap();
}

function setView(nextView) {
  view = nextView;
  byId("mission-view").setAttribute("aria-pressed", String(view === "mission"));
  byId("checker-view").setAttribute("aria-pressed", String(view === "checker"));
  byId("mission-controls").hidden = view !== "mission";
  byId("checker-controls").hidden = view !== "checker";
  clearResult();
}

function metric(label, value) {
  const element = node("div", undefined, "metric");
  element.append(node("span", label), node("strong", value));
  return element;
}

function renderDetails(method) {
  selected = method;
  const scenario = currentScenario();
  const { result, planning_message: message } = results[method];
  const { understanding, planning, safety } = result;
  const mission = understanding.mission;
  const invalidShape = method === "checker" && !safety.checks.route_shape;
  const route = invalidShape ? [] : (planning.route || []);
  const budget = [];
  if (planning.shortest_moves !== undefined) budget.push(metric("Shortest route", `${planning.shortest_moves} moves`));
  if (method === "checker" && route.length) budget.push(metric("Candidate length", `${route.length - 1} moves`));
  if (result.policy.maximum_moves != null) budget.push(metric("Distance limit", `${result.policy.maximum_moves} moves`));
  const remaining = safety.battery_remaining ?? planning.projected_battery_remaining;
  if (remaining != null) budget.push(metric("Battery left", `${remaining} units`));
  if (mission) budget.push(metric("Reserve", `${mission.minimum_battery_reserve} units`));
  byId("budgets").replaceChildren(...budget);
  const reasons = [message, ...(safety.errors || [])].filter(Boolean);
  if (safety.status === "not_run" && planning.reason_code !== "distance_limit") {
    reasons.push("Route checks did not run.");
  }
  byId("reason").textContent = reasons.join(" ");
  byId("checks").replaceChildren(...Object.entries(safety.checks || {}).map(([rule, passed]) => (
    node("li", `${checkNames[rule] || humanize(rule)} · ${passed ? "Pass" : "Fail"}`, passed ? "good" : "bad")
  )));
  byId("structured").textContent = JSON.stringify(result, null, 2);
  byId("details").hidden = false;
  for (const button of byId("comparison").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.method === selected));
  }
  renderRoute(scenario, mission, route, safety);
}

function renderResults() {
  const scenario = currentScenario();
  const entries = Object.entries(results);
  const cards = [];
  for (const [method, { result }] of entries) {
    const { understanding, planning, safety } = result;
    const card = node("article", undefined, "comparison-card");
    card.append(node("h3", methods[method]));
    const decision = method === "checker" ? safety.status : humanize(understanding.status);
    const tone = safety.passed ? "good" : (missionFailed(planning, safety) ? "bad" : "caution");
    card.append(node("p", decision.charAt(0).toUpperCase() + decision.slice(1), tone));
    if (understanding.message) card.append(node("p", understanding.message, "muted"));
    if (result.reference) {
      const reference = result.reference;
      const expectedPass = reference.failed_checks.length === 0;
      const failed = Object.keys(safety.checks).filter((rule) => !safety.checks[rule]);
      const matches = safety.passed === expectedPass &&
        safety.battery_remaining === reference.battery_remaining &&
        failed.length === reference.failed_checks.length &&
        failed.every((rule) => reference.failed_checks.includes(rule));
      card.append(node("p", `Expected to ${expectedPass ? "pass" : "fail"}. ${reference.reason}`, "muted"));
      card.append(node("p", matches ? "Matches the reference." : "Differs from the reference.", matches ? "good" : "caution"));
    }
    if (understanding.mission) {
      const names = understanding.mission.target_ids.map((id) => targetName(scenario, id));
      card.append(node("p", `${names.join(", ")} · reserve ${understanding.mission.minimum_battery_reserve} units · return home`));
    }
    if (understanding.field_tags?.length) {
      const request = Array.from(byId("request").value);
      const evidence = node("p", undefined, "field-evidence");
      let position = 0;
      for (const tag of understanding.field_tags) {
        evidence.append(request.slice(position, tag.start).join(""));
        const mark = node("mark", tag.text, "field-" + tag.kind);
        mark.title = tag.kind === "target" ? "Inspection target" : "Battery reserve";
        evidence.append(mark);
        position = tag.end;
      }
      evidence.append(request.slice(position).join(""));
      card.append(node("p", "Tagged phrases · target in blue, reserve in amber", "muted"), evidence);
    }
    if (method !== "checker" && planning.status !== "not_run") {
      card.append(node("p", `Planning ${planning.status} · checks ${humanize(safety.status)}`, "muted"));
    }
    if (entries.length > 1) {
      const button = node("button", `Inspect ${methods[method]} result`);
      button.type = "button";
      button.dataset.method = method;
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => renderDetails(method));
      card.append(button);
    }
    cards.push(card);
  }
  byId("comparison").replaceChildren(...cards);
  byId("status").textContent = entries.length > 1
    ? "Same request and map. Select a method to see its plan and checks."
    : (view === "checker" ? "The checker evaluated the supplied route directly." : "Results for the current request.");
  const firstRoute = entries.find(([, item]) => item.result.safety.passed);
  renderDetails((firstRoute || entries[0])[0]);
}

function missionFailed(planning, safety) {
  return planning.status === "infeasible" || planning.status === "error" || safety.passed === false;
}

async function submit(path, payload) {
  if (busy || !scenarios.length) return;
  clearResult();
  busy = true;
  const controls = ["mission-view", "checker-view", "scenario", "example", "request", "method", "distance", "run", "checker-case", "check"];
  controls.forEach((id) => { byId(id).disabled = true; });
  byId("status").textContent = "Working on the simulation...";
  try {
    const response = await fetch(path, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.message || "The request failed.");
    if (view === "checker") {
      results = { checker: { result: {
        understanding: { mission: data.mission },
        planning: { status: "candidate", route: data.route },
        safety: { ...data.safety, status: data.safety.passed ? "passed" : "failed" },
        policy: { maximum_moves: data.maximum_moves },
        reference: data.reference,
      } } };
    } else {
      results = data.results || { [payload.method]: data };
    }
    renderResults();
  } catch (error) {
    clearResult();
    byId("error").textContent = error.message;
    byId("error").hidden = false;
    byId("status").textContent = "No result available.";
  } finally {
    busy = false;
    controls.forEach((id) => { byId(id).disabled = false; });
  }
}

byId("mission-view").addEventListener("click", () => setView("mission"));
byId("checker-view").addEventListener("click", () => setView("checker"));
byId("mission-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const distance = byId("distance");
  submit("/api/mission", {
    scenario: byId("scenario").value,
    method: byId("method").value,
    request: byId("request").value,
    maximum_moves: distance.value === "" ? null : distance.valueAsNumber,
  });
});
byId("checker-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submit("/api/check", { case: byId("checker-case").value });
});
byId("example").addEventListener("change", () => {
  if (!byId("example").value) return;
  const [scenario, request, distance] = examples[byId("example").value];
  byId("scenario").value = scenario;
  byId("request").value = request;
  byId("distance").value = distance;
  clearResult();
});
for (const id of ["scenario", "request", "distance"]) {
  byId(id).addEventListener("input", () => {
    byId("example").value = "";
    clearResult();
  });
}
byId("method").addEventListener("change", clearResult);
byId("checker-case").addEventListener("change", clearResult);

function seek(step) {
  stopPlayback();
  showStep(step);
}

byId("step").addEventListener("input", () => seek(byId("step").valueAsNumber));
byId("previous").addEventListener("click", () => seek(byId("step").valueAsNumber - 1));
byId("next").addEventListener("click", () => seek(byId("step").valueAsNumber + 1));
byId("play").addEventListener("click", () => {
  if (!replay) return;
  if (timer !== null) {
    stopPlayback();
    return;
  }
  if (byId("step").valueAsNumber === replay.trace.length - 1) showStep(0);
  byId("play").textContent = "Pause";
  timer = setInterval(() => showStep(byId("step").valueAsNumber + 1), 320);
});

async function initialize() {
  try {
    const response = await fetch("/api/scenarios");
    const data = await response.json();
    if (!response.ok) throw new Error(data.message || "Could not load maps.");
    scenarios = data.scenarios;
    checkerScenario = data.checker_scenario;
    byId("checker-case").replaceChildren(...data.checker_cases.map(({ title, id }) => new Option(title, id)));
    byId("scenario").replaceChildren(...scenarios.map((scenario) => {
      const option = node("option", mapNames[scenario.id] || humanize(scenario.id));
      option.value = scenario.id;
      return option;
    }));
    for (const method of ["learned", "both"]) {
      byId("method").querySelector(`[value="${method}"]`).disabled = !data.learned_available;
    }
    byId("method").querySelector('[value="fields"]').disabled = !data.fields_available;
    byId("method").querySelector('[value="all"]').disabled = !data.learned_available || !data.fields_available;
    const missing = [];
    if (!data.learned_available) missing.push("Run python -m safe_flight.train for v1.");
    if (!data.fields_available) missing.push("Run python -m safe_flight.learned_fields for v2.");
    byId("model-note").textContent = missing.join(" ");
    byId("model-note").hidden = !missing.length;
    for (const id of ["scenario", "example", "run", "checker-view"]) byId(id).disabled = false;
    byId("example").value = "detour";
    byId("example").dispatchEvent(new Event("change"));
  } catch (error) {
    byId("error").textContent = error.message;
    byId("error").hidden = false;
  }
}

initialize();
