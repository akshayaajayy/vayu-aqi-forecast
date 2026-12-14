/* Vayu · AQI Forecast – front-end logic.
   All prediction work happens on the server; this file only validates input,
   shows results and draws charts. */

(function () {
  "use strict";

  const cfg = JSON.parse(document.getElementById("app-config").textContent);
  const COLORS = Object.fromEntries(cfg.categories.map((c) => [c.name, c.color]));
  const BLUE = "#1557c7";
  const NAVY = "#12294f";
  const GRID = "#e9eef5";
  const FONT = "IBM Plex Sans, system-ui, sans-serif";

  const FIELDS = {
    city: "City",
    date: "Date",
    aqi: "Current AQI",
    lag1: "AQI 1 day ago",
    lag2: "AQI 2 days ago",
    lag3: "AQI 3 days ago",
    lag7: "AQI 7 days ago",
    roll3: "3-day rolling average",
    roll7: "7-day rolling average",
  };
  const NUMERIC = ["aqi", "lag1", "lag2", "lag3", "lag7", "roll3", "roll7"];

  const form = document.getElementById("predict-form");
  const el = (id) => document.getElementById(id);

  // -------------------------------------------------------------- navigation
  const nav = document.querySelector(".app-nav");
  const onScroll = () => nav.classList.toggle("is-scrolled", window.scrollY > 8);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Close the mobile menu after a link is chosen.
  const navMenu = el("navMenu");
  navMenu.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => {
    if (navMenu.classList.contains("show") && window.bootstrap) {
      bootstrap.Collapse.getOrCreateInstance(navMenu).hide();
    }
  }));

  // ------------------------------------------------------------- form setup
  const dateInput = el("date");
  const today = new Date();
  const todayStr = [
    today.getFullYear(),
    String(today.getMonth() + 1).padStart(2, "0"),
    String(today.getDate()).padStart(2, "0"),
  ].join("-");
  dateInput.value = todayStr;

  function setError(name, message) {
    const input = form.elements[name];
    if (!input) return;
    input.classList.toggle("is-invalid", Boolean(message));
    const fb = input.parentElement.querySelector(".invalid-feedback");
    if (fb) fb.textContent = message || "";
  }
  function clearErrors() {
    Object.keys(FIELDS).forEach((n) => setError(n, ""));
  }

  function clientValidate(values) {
    const errors = {};
    if (!values.city) errors.city = "Select a city.";
    if (!values.date) errors.date = "Select a date.";
    NUMERIC.forEach((n) => {
      const raw = values[n];
      if (raw === "") errors[n] = `${FIELDS[n]} is required.`;
      else if (!Number.isFinite(Number(raw))) errors[n] = `${FIELDS[n]} must be a number.`;
      else if (Number(raw) < 0) errors[n] = `${FIELDS[n]} cannot be negative.`;
    });
    return errors;
  }

  // ----------------------------------------------------------------- result
  function showOnly(which) {
    el("result-empty").classList.toggle("d-none", which !== "empty");
    el("result-error").classList.toggle("d-none", which !== "error");
    el("result-body").classList.toggle("d-none", which !== "body");
  }

  function formatDate(iso) {
    const [y, m, d] = iso.split("-").map(Number);
    return new Date(y, m - 1, d).toLocaleDateString("en-IN", {
      day: "numeric", month: "long", year: "numeric",
    });
  }

  function renderResult(r) {
    el("res-date").textContent = formatDate(r.forecast_date);
    el("res-city").textContent = r.city;
    el("res-category").textContent = r.category;
    el("res-badge").style.setProperty("--cat", r.color);
    el("res-range").textContent = `AQI ${r.aqi_range}`;
    el("res-conf").textContent = `${(r.confidence * 100).toFixed(1)}%`;
    el("res-explain").textContent = r.explanation;

    const warn = el("res-warnings");
    warn.innerHTML = "";
    r.warnings.forEach((w) => {
      const div = document.createElement("div");
      div.className = "result-warn";
      div.textContent = w;
      warn.appendChild(div);
    });

    const probs = el("res-probs");
    probs.innerHTML = "";
    r.probabilities.forEach((p) => {
      const row = document.createElement("div");
      row.className = "prob-row" + (p.category === r.category ? " is-top" : "");
      row.innerHTML =
        '<span class="prob-name"></span>' +
        '<div class="prob-track"><div class="prob-fill"></div></div>' +
        '<span class="prob-val"></span>';
      row.querySelector(".prob-name").textContent = p.category;
      row.querySelector(".prob-val").textContent = `${(p.probability * 100).toFixed(1)}%`;
      const fill = row.querySelector(".prob-fill");
      fill.style.setProperty("--c", p.color);
      probs.appendChild(row);
      requestAnimationFrame(() => requestAnimationFrame(() => {
        fill.style.width = `${(p.probability * 100).toFixed(1)}%`;
      }));
    });
    showOnly("body");
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearErrors();

    const values = {};
    Object.keys(FIELDS).forEach((n) => (values[n] = form.elements[n].value.trim()));

    const errors = clientValidate(values);
    if (Object.keys(errors).length) {
      Object.entries(errors).forEach(([n, m]) => setError(n, m));
      form.querySelector(".is-invalid").focus();
      return;
    }

    const btn = el("submit-btn");
    const spinner = btn.querySelector(".spinner-border");
    btn.disabled = true;
    spinner.classList.remove("d-none");
    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(values),
      });
      let data = null;
      try { data = await resp.json(); } catch (_) { /* non-JSON response */ }

      if (resp.ok && data && data.ok) {
        renderResult(data.result);
      } else if (data && data.errors) {
        Object.entries(data.errors).forEach(([n, m]) => setError(n, m));
        el("result-error").textContent = data.error || "Please correct the highlighted fields.";
        showOnly("error");
      } else {
        el("result-error").textContent =
          (data && data.error) || "Something went wrong. Please try again.";
        showOnly("error");
      }
    } catch (_) {
      el("result-error").textContent =
        "Could not reach the server. Check that the Flask app is still running.";
      showOnly("error");
    } finally {
      btn.disabled = false;
      spinner.classList.add("d-none");
    }
  });

  el("reset-btn").addEventListener("click", () => {
    clearErrors();
    showOnly("empty");
    setTimeout(() => { dateInput.value = todayStr; }, 0);
  });

  // Sample values: for trying the form only. They are not real readings.
  el("example-btn").addEventListener("click", () => {
    const sample = { aqi: 182, lag1: 175, lag2: 168, lag3: 190, lag7: 160, roll3: 175, roll7: 171 };
    Object.entries(sample).forEach(([n, v]) => (form.elements[n].value = v));
    clearErrors();
  });

  // ------------------------------------------------------------- dashboard
  const dashSelect = el("dash-city");
  cfg.historyCities.forEach((c) => {
    const o = document.createElement("option");
    o.value = c;
    o.textContent = c;
    dashSelect.appendChild(o);
  });

  const baseLayout = {
    margin: { l: 50, r: 16, t: 10, b: 44 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: FONT, color: "#2b3a50", size: 12 },
    xaxis: { gridcolor: GRID, zeroline: false, linecolor: "#cfd8e4" },
    yaxis: { gridcolor: GRID, zeroline: false, title: { text: "AQI" } },
    hoverlabel: { font: { family: FONT }, bgcolor: "#0b1d3a", bordercolor: "#0b1d3a" },
  };
  const plotCfg = { responsive: true, displaylogo: false };

  function layout(extra) {
    return Object.assign({}, baseLayout, extra || {});
  }

  function drawCharts(d) {
    Plotly.react("chart-trend", [{
      x: d.trend.x, y: d.trend.y, type: "scatter", mode: "lines",
      line: { color: BLUE, width: 2 }, fill: "tozeroy", fillcolor: "rgba(21,87,199,0.07)", name: d.city,
      hovertemplate: "%{x|%b %Y}: %{y:.1f}<extra></extra>",
    }], layout(), plotCfg);

    Plotly.react("chart-compare", [{
      x: d.comparison.cities, y: d.comparison.mean, type: "bar",
      marker: { color: NAVY }, hovertemplate: "%{x}: %{y:.1f}<extra></extra>",
    }], layout({ margin: { l: 50, r: 16, t: 10, b: 90 }, xaxis: { tickangle: -40 }, yaxis: { gridcolor: GRID, title: { text: "Mean AQI" } } }), plotCfg);

    Plotly.react("chart-dist", [{
      x: d.distribution.labels, y: d.distribution.counts, type: "bar",
      marker: { color: d.distribution.labels.map((l) => COLORS[l]) },
      hovertemplate: "%{x}: %{y:,} days<extra></extra>",
    }], layout({ xaxis: { tickangle: -30 }, yaxis: { gridcolor: GRID, title: { text: "Days" } }, margin: { l: 56, r: 16, t: 10, b: 70 } }), plotCfg);

    const traces = [{
      x: d.seasonal.months, y: d.seasonal.city, type: "scatter", mode: "lines+markers",
      line: { color: BLUE, width: 2.5 }, marker: { size: 7, color: BLUE }, name: d.city === "All" ? "All cities" : d.city,
      hovertemplate: "%{x}: %{y:.1f}<extra>%{fullData.name}</extra>",
    }];
    if (d.city !== "All") {
      traces.push({
        x: d.seasonal.months, y: d.seasonal.overall, type: "scatter", mode: "lines",
        line: { color: "#94a3b8", width: 2, dash: "dash" }, name: "All cities",
        hovertemplate: "%{x}: %{y:.1f}<extra>All cities</extra>",
      });
    }
    Plotly.react("chart-season", traces, layout({ showlegend: d.city !== "All", legend: { orientation: "h", y: 1.12 }, xaxis: { type: "category", gridcolor: GRID, zeroline: false } }), plotCfg);
  }

  async function loadDashboard(city) {
    const msg = el("dash-message");
    try {
      const resp = await fetch(`/api/dashboard?city=${encodeURIComponent(city)}`);
      const d = await resp.json();
      if (!d.available) {
        msg.textContent = "Historical charts need aqi_cleaned.csv in the project folder. " + (d.error || "");
        msg.classList.remove("d-none");
        el("dash-charts").classList.add("d-none");
        return;
      }
      if (d.error) throw new Error(d.error);
      msg.classList.add("d-none");
      el("dash-charts").classList.remove("d-none");
      el("sum-rows").textContent = d.summary.rows.toLocaleString("en-IN");
      el("sum-mean").textContent = d.summary.mean_aqi;
      el("sum-range").textContent = `${d.summary.date_min} to ${d.summary.date_max}`;
      el("dash-summary").classList.remove("d-none");
      drawCharts(d);
    } catch (err) {
      msg.textContent = "Could not load the historical charts. " + (err.message || "");
      msg.classList.remove("d-none");
    }
  }

  dashSelect.addEventListener("change", () => loadDashboard(dashSelect.value));
  loadDashboard("All");
})();
