(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const report = JSON.parse($("report-data").textContent);
  const number = new Intl.NumberFormat("en-US");
  const signed = new Intl.NumberFormat("en-US", { signDisplay: "exceptZero", minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const date = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
  const svgNS = "http://www.w3.org/2000/svg";

  function element(tag, label, className) {
    const node = document.createElement(tag);
    if (label != null) node.textContent = label;
    if (className) node.className = className;
    return node;
  }

  function svgElement(tag, attributes) {
    const node = document.createElementNS(svgNS, tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    return node;
  }

  function percent(value) {
    const digits = value > 0 && value < 0.001 ? 4 : 2;
    return `${(value * 100).toFixed(digits)}%`;
  }

  const items = (value) => value == null ? "—" : number.format(value);
  const error = (value) => value == null ? "—" : `${(value * 100).toPrecision(3)} pp`;
  const meta = (...parts) => parts.filter((part) => part).join(" · ");
  const utc = (seconds) => new Date(seconds * 1000).toISOString().slice(0, 16).replace("T", " ") + " UTC";

  function settings(score) {
    return meta(score.metric, score.filter !== "none" && score.filter,
      score.shots != null && `${score.shots}-shot`, score.n != null && `${items(score.n)} items`);
  }

  function showTable(title, headers, rows) {
    const table = element("table");
    const head = table.createTHead().insertRow();
    for (const heading of headers) {
      const th = element("th", heading);
      th.scope = "col";
      head.append(th);
    }
    const body = table.createTBody();
    for (const [name, ...values] of rows) {
      const row = body.insertRow();
      const th = element("th", name);
      th.scope = "row";
      row.append(th, ...values.map((value) => element("td", value)));
    }
    const scroll = element("div", null, "table-scroll");
    scroll.setAttribute("role", "region");
    scroll.setAttribute("aria-label", title);
    scroll.tabIndex = 0;
    scroll.append(table);
    const details = element("details");
    details.append(element("summary", title), scroll);
    return details;
  }

  function chart(points, { axis, label, format, active, reference, stepped, cap = Infinity, onSelect }) {
    const xMin = points[0].x;
    const xMax = points.at(-1).x;
    const values = points.map((point) => point.y);
    if (reference) values.push(reference.y);
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    const margin = Math.max((hi - lo) * 0.08, cap === 1 ? 0.005 : 0.0001);
    const low = stepped ? 0 : Math.max(0, lo - margin);
    const high = Math.min(cap, hi + margin);
    const x = (value) => xMax === xMin ? 150 : 5 + 290 * (value - xMin) / (xMax - xMin);
    const y = (value) => 100 - 100 * (value - low) / (high - low);
    const svg = svgElement("svg", { viewBox: "0 0 300 100", preserveAspectRatio: "none", "aria-hidden": "true" });
    const figure = element("figure", null, "plot");
    const frame = element("div", null, "plot-frame");
    const yLabels = element("div", null, "axis axis-y");
    const xLabels = element("div", null, "axis axis-x");
    frame.setAttribute("aria-hidden", "true");
    for (const ratio of [0, 0.5, 1]) {
      const tick = low + (high - low) * (1 - ratio);
      yLabels.append(element("span", format(tick)));
      svg.append(svgElement("line", { x1: 0, x2: 300, y1: 100 * ratio, y2: 100 * ratio, class: "chart-grid" }));
    }

    let path = "";
    let last = null;
    const dots = [];
    for (const point of points) {
      const px = x(point.x);
      const py = y(point.y);
      if (!last || point.gap) path += `M${px},${py}`;
      else if (stepped) path += `H${px}V${py}`;
      else path += `L${px},${py}`;
      last = point;
      dots.push(svgElement("path", { d: `M${px},${py}h.01`, class: "chart-dot" }));
    }
    if (stepped) {
      svg.append(svgElement("path", { d: `${path}V100H${x(xMin)}Z`, class: "chart-area" }));
    }
    if (reference) {
      svg.append(svgElement("line", { x1: 0, x2: 300, y1: y(reference.y), y2: y(reference.y), class: "chart-reference" }));
    }
    svg.append(svgElement("path", { d: path, class: "chart-line" }), ...dots);
    const xLabel = axis === "step" ? (n) => `Step ${items(n)}` : (n) => date.format(n * 1000);
    xLabels.append(element("span", xLabel(xMin)), element("span", xMax !== xMin ? xLabel(xMax) : ""));
    frame.append(yLabels, svg, xLabels);
    const reading = element("p", null, "reading");
    reading.setAttribute("aria-live", "polite");
    figure.tabIndex = 0;
    figure.setAttribute("aria-label", `${label}. Use arrow keys to inspect.${onSelect ? " Press Enter to select a checkpoint." : ""}`);
    figure.append(frame, reading);

    let index = active;
    const inspect = (next) => {
      dots[index].classList.remove("is-active");
      index = Math.max(0, Math.min(points.length - 1, next));
      dots[index].classList.add("is-active");
      reading.textContent = points[index].detail;
    };
    inspect(active);

    const nearest = (event) => {
      const rect = svg.getBoundingClientRect();
      const px = 300 * (event.clientX - rect.left) / rect.width;
      const py = 100 * (event.clientY - rect.top) / rect.height;
      // The x coordinate identifies a checkpoint. Use y to resolve repeated steps.
      const distance = (point) => Math.abs(x(point.x) - px) + Math.abs(y(point.y) - py) / 1000;
      return points.reduce((best, point, i) => distance(point) < distance(points[best]) ? i : best, 0);
    };
    frame.addEventListener("pointermove", (event) => {
      if (event.pointerType === "mouse") inspect(nearest(event));
    });
    figure.addEventListener("pointerleave", () => { if (document.activeElement !== figure) inspect(active); });
    frame.addEventListener("click", (event) => {
      inspect(nearest(event));
      if (onSelect) onSelect(points[index].run, false);
    });
    figure.addEventListener("keydown", (event) => {
      switch (event.key) {
        case "ArrowLeft": inspect(index - 1); break;
        case "ArrowRight": inspect(index + 1); break;
        case "Home": inspect(0); break;
        case "End": inspect(points.length - 1); break;
        case "Enter":
        case " ":
          if (!onSelect) return;
          onSelect(points[index].run, true);
          break;
        default: return;
      }
      event.preventDefault();
    });
    return figure;
  }

  function ranking(dataset, run, score) {
    const subject = { model: dataset.model, revision: run.revision, value: score.value, stderr: score.stderr, role: "Subject" };
    const rows = [subject, ...score.references.map((row) => ({ ...row, role: "Reference" }))];
    rows.sort((a, b) => b.value - a.value);
    return rows.map((row) => ({ ...row, rank: score.references.length ? rows.findIndex((r) => r.value === row.value) + 1 : null }));
  }

  function bars(rows) {
    const list = element("ul", null, "ranks");
    for (const row of rows) {
      const li = element("li", null, `rank-row${row.role === "Subject" ? " subject" : ""}`);
      const bar = element("meter");
      bar.min = 0;
      bar.max = 1;
      bar.value = row.value;
      bar.setAttribute("aria-hidden", "true");
      li.append(element("span", `#${row.rank}`, "rank-number"), element("span", row.model),
        element("strong", percent(row.value)), bar);
      list.append(li);
    }
    return list;
  }

  function sameProtocol(a, b) {
    // Unknown shot counts or split sizes cannot establish comparability.
    return a && a.shots != null && a.n != null && ["metric", "filter", "shots", "n", "version"].every((field) => a[field] === b[field]);
  }

  function benchmarkCard(dataset, task, selected, score) {
    const run = dataset.runs[selected];
    const name = report.tasks[task];
    const card = element("article", null, "card");
    card.dataset.task = task;
    const readout = element("p", null, "readout");
    readout.append(element("strong", percent(score.value), "score"));
    const points = [];
    dataset.runs.forEach((previousRun, index) => {
      const previous = previousRun.scores[task];
      if (index !== selected && !sameProtocol(previous, score)) return;
      points.push({ x: previousRun.x, y: previous.value, run: index,
        gap: points.length > 0 && points.at(-1).run + 1 !== index,
        detail: meta(previousRun.label, percent(previous.value),
          previous.stderr != null && `±${error(previous.stderr)}`, previousRun.revision?.slice(0, 8)) });
    });
    const active = points.findIndex((point) => point.run === selected);
    const prior = points[active - 1];
    if (prior) {
      const delta = (score.value - prior.y) * 100;
      readout.append(element("span", `${signed.format(delta)} pp from ${dataset.runs[prior.run].label}`, "muted"));
    }
    card.append(element("h3", name), element("p", settings(score), "muted"), readout);
    const ranked = ranking(dataset, run, score);
    const best = ranked.find((row) => row.role === "Reference");
    if (points.length > 1) {
      card.append(chart(points, { axis: dataset.axis, label: `${name} checkpoint history`,
        format: percent, active, cap: 1, reference: best && { y: best.value },
        onSelect: (index, focus) => selectCheckpoint(index, focus ? task : null) }));
      if (best) card.append(element("p", `Dashed line · ${best.model} at ${percent(best.value)}`, "muted"));
    }
    if (best) card.append(bars(ranked));
    return card;
  }

  function rowData(dataset, run) {
    return Object.entries(report.tasks).flatMap(([task, name]) => {
      const score = run.scores[task];
      if (!score) return [];
      return ranking(dataset, run, score).map((row) => ({ ...row, task, name, metric: score.metric,
        filter: score.filter, shots: score.shots, n: score.n }));
    });
  }

  function selectCheckpoint(index, focusTask) {
    const dataset = report.datasets[$("dataset").value];
    const run = dataset.runs[index];
    $("checkpoint").value = index;
    $("run-meta").textContent = meta(dataset.setup, run.harness, run.label);
    $("revision").textContent = run.revision ? run.revision.slice(0, 12) : "";
    const cards = Object.keys(report.tasks).filter((task) => run.scores[task])
      .map((task) => benchmarkCard(dataset, task, index, run.scores[task]));
    $("cards").replaceChildren(...cards);
    const rows = rowData(dataset, run).map((row) => [row.name, row.model, meta(row.metric, row.filter),
      row.shots ?? "—", items(row.n), percent(row.value), error(row.stderr), row.rank ?? "—"]);
    const table = showTable("View checkpoint data", ["Benchmark", "Model", "Metric / filter", "Shots", "Items",
      "Score", "Std. error", "Rank"], rows);
    const methods = element("details");
    const body = element("div", null, "methods");
    const source = element("p", "Results file ");
    source.append(element("code", run.source));
    body.append(source);
    if (run.revision) {
      const revision = element("p", "Checkpoint revision ");
      revision.append(element("code", run.revision));
      body.append(revision);
    }
    for (const note of run.notes ?? []) body.append(element("p", note));
    if (run.citation) {
      const link = element("a", "Original Qroze publication and reproduction details");
      link.href = run.citation;
      const citation = element("p");
      citation.append(link);
      body.append(citation);
    }
    methods.append(element("summary", "Sources and evaluation settings"), body);
    $("benchmark-data").replaceChildren(table, methods);
    if (focusTask) cards.find((card) => card.dataset.task === focusTask)?.querySelector(".plot")?.focus({ preventScroll: true });
  }

  function selectDataset() {
    const { runs } = report.datasets[$("dataset").value];
    $("checkpoint").replaceChildren(...runs.map((run, i) => new Option(meta(run.label, run.revision?.slice(0, 8)), i)));
    selectCheckpoint(runs.length - 1);
  }

  function csvCell(value) {
    let field = String(value ?? "");
    if (typeof value === "string" && /^\s*[=+\-@]/.test(field)) field = `'${field}`;
    return `"${field.replaceAll('"', '""')}"`;
  }

  function download() {
    const dataset = report.datasets[$("dataset").value];
    const run = dataset.runs[$("checkpoint").value];
    const rows = [["benchmark", "model", "role", "revision", "checkpoint", "metric", "filter", "shots",
      "items", "score_fraction", "stderr_fraction", "rank", "evaluation_settings", "source"]];
    for (const row of rowData(dataset, run)) {
      rows.push([row.task, row.model, row.role, row.revision, run.label, row.metric, row.filter,
        row.shots, row.n, row.value, row.stderr, row.rank, meta(dataset.setup, run.harness), run.source]);
    }
    const csv = rows.map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = element("a");
    link.href = url;
    link.download = `crowdeval-${run.label.toLowerCase().replace(/[^a-z0-9-]+/g, "-")}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function renderTraining(log) {
    let total = 0;
    const rounds = log.rounds.map((round) => {
      total += round.tokens;
      return { ...round, total };
    });
    const latest = rounds.at(-1);
    const display = (amount) => `${(amount / 1e9).toFixed(2)}B`;
    const cards = [
      { title: "Training loss", field: "loss", format: (loss) => loss.toFixed(2),
        description: "Average batch loss per logged round", detail: (round) => `${round.loss} loss` },
      { title: "Cumulative logged tokens", field: "total", format: display, stepped: true,
        description: `${items(rounds.length)} applied rounds in the log`, detail: (round) => `${items(round.total)} tokens` },
    ];
    for (const { title, field, format, description, detail, stepped } of cards) {
      const card = element("article", null, "card");
      const readout = element("p", null, "readout");
      readout.append(element("strong", format(latest[field]), "score"));
      const points = rounds.map((round) => ({ x: round.x, y: round[field],
        detail: meta(round.label, utc(round.x), detail(round)) }));
      card.append(element("h3", title), element("p", description, "muted"), readout,
        chart(points, { axis: "date", label: title, format, active: points.length - 1, stepped }));
      $("training-cards").append(card);
    }
    const rows = rounds.map((round) => [round.label, utc(round.x), round.loss, items(round.tokens), items(round.total)]);
    $("training-data").append(showTable("View training round data", ["Round", "Ended (UTC)", "Loss", "Tokens", "Cumulative tokens"], rows));
    const source = element("a", "Source round log");
    source.href = log.source;
    $("training-source").append(`Snapshot ${log.updated.slice(0, 10)} · `, source);
    $("training").hidden = false;
    $("training-link").hidden = false;
  }

  $("dataset").append(...report.datasets.map((dataset, i) => new Option(dataset.label, i)));
  $("dataset").addEventListener("change", selectDataset);
  $("checkpoint").addEventListener("change", (event) => selectCheckpoint(Number(event.target.value)));
  $("download").addEventListener("click", download);
  selectDataset();
  if (report.training) renderTraining(report.training);
  $("dashboard").hidden = false;
})();
