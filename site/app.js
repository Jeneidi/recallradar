(() => {
  const $ = (id) => document.getElementById(id);
  const listSelect = $("list-select"), group = $("group-select"), box = $("flag-list"), status = $("demo-status"), more = $("more");
  const FORECAST = "2027";
  const SHORT = 10;
  let open = false;

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  };
  const day = (iso, options) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-US", options);
  const month = (iso) => day(iso, { month: "long", year: "numeric" });
  const sentence = (text) => text.charAt(0).toUpperCase() + text.slice(1);
  const company = (name) => name.split(" ").map((w) => (w.length > 3 ? w[0] + w.slice(1).toLowerCase() : w)).join(" ");

  function card(item, place, past) {
    const row = el("div", "flag-row");
    const copy = el("div", "flag-copy"), title = el("div", "flag-title");
    title.append(el("span", "flag-label", item.name));
    if (item.recall) title.append(el("b", "stamp tag", "Recalled"));
    copy.append(title);
    if (item.why.length) copy.append(el("p", "flag-reason", `${sentence(item.why.join(", "))}.`));
    const makers = item.makers.length ? ` Most from ${item.makers.map(company).join(", ")}.` : "";
    copy.append(el("p", "data-note", `Code ${item.code}. ${item.reports.toLocaleString("en-US")} reports in a year, ${item.deaths.toLocaleString("en-US")} involving a death.${makers}`));
    if (item.recall) copy.append(el("p", "flag-reason", `${day(item.recall.start, { month: "short", day: "numeric", year: "numeric" })}, ${item.recall.firm}: ${item.recall.reason}${item.recall.reason.length >= 180 ? "..." : ""}`));
    else if (past) copy.append(el("p", "data-note", "No Class I recall found in the next 12 months."));
    row.append(el("span", "flag-code", place), copy);
    return row;
  }

  function render(results) {
    const forecast = listSelect.value === FORECAST;
    const picks = (forecast ? results.forecast.list : results.lists[listSelect.value])[group.value];
    box.replaceChildren(...picks.slice(0, open ? picks.length : SHORT).map((item, i) => card(item, i + 1, !forecast)));
    more.hidden = false;
    more.textContent = open ? "Show the top 10" : `Show all ${picks.length}`;
    if (forecast) {
      status.textContent = "Forecast for January to December 2027. Nobody knows the answers yet.";
    } else {
      const row = results.by_snapshot.find((r) => r.snapshot === listSelect.value);
      const fresh = group.value === "fresh";
      status.textContent = `${fresh ? row.fresh_hits.model : row.hits.model} of these 100 had a Class I recall in the next 12 months. ${fresh ? row.fresh_positives : row.positives} device types in the group had one.`;
    }
  }

  function chart(results) {
    $("backtest-chart").replaceChildren(...results.by_snapshot.map((row) => {
      const wrapper = el("div", "chart-row"), bars = el("div", "chart-bars");
      for (const [key, name, extra] of [["model", "RecallRadar", ""], ["history", "Recall history alone", " volume"]]) {
        const share = Math.round((100 * row.fresh_hits[key]) / row.fresh_positives);
        const bar = el("div", `bar${extra}`), fill = el("i");
        fill.style.width = `${share}%`;
        bar.title = `${name}: ${row.fresh_hits[key]} of ${row.fresh_positives} (${share}%)`;
        bar.setAttribute("role", "img");
        bar.setAttribute("aria-label", `${month(row.snapshot)}, ${bar.title}`);
        bar.append(fill);
        bars.append(bar);
      }
      wrapper.append(el("span", "chart-label", day(row.snapshot, { month: "short", year: "numeric" })), bars);
      return wrapper;
    }));
  }

  fetch("results.json").then((response) => {
    if (!response.ok) throw new Error(`results.json ${response.status}`);
    return response.json();
  }).then((results) => {
    listSelect.append(new Option("2027 forecast", FORECAST));
    for (const snapshot of Object.keys(results.lists).reverse()) listSelect.append(new Option(`${month(snapshot)} list`, snapshot));
    const change = () => { open = false; render(results); };
    listSelect.addEventListener("change", change);
    group.addEventListener("change", change);
    more.addEventListener("click", () => { open = !open; render(results); });
    render(results);
    chart(results);
  }).catch((error) => {
    status.textContent = "The saved lists could not be loaded.";
    console.error(error);
  });
})();
