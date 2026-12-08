/* ============================================================
   charts.js — shared Chart.js wrapper (vendored, zero-CDN).
   RTL-aware defaults, platform palette, resize-safe helpers.
   Every chart: lazy-loaded from /static/vendor/chart.umd.min.js,
   destroyed automatically via the returned cleanup handle.
   ============================================================ */

let _chartjs = null;
let _loading = null;

/** Load (once) the vendored Chart.js UMD build. */
export function loadChartJS() {
  if (_chartjs) return Promise.resolve(_chartjs);
  if (_loading) return _loading;
  _loading = new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "/static/vendor/chart.umd.min.js";
    script.onload = () => {
      _chartjs = window.Chart || null;
      if (_chartjs) {
        _chartjs.defaults.font.family =
          "'Noto Sans Arabic','Segoe UI',Tahoma,sans-serif";
        _chartjs.defaults.color = "rgba(178,190,214,0.85)";
        _chartjs.defaults.borderColor = "rgba(122,138,170,0.16)";
        _chartjs.defaults.animation.duration = 350;
      }
      resolve(_chartjs);
    };
    script.onerror = () => reject(new Error("chart library unavailable"));
    document.head.append(script);
  });
  return _loading;
}

/* Platform palette — matches the CSS chart tokens (app.css). */
export const PALETTE = {
  blue: "#5aa2e8",
  cyan: "#39c5cf",
  amber: "#e8b34c",
  emerald: "#3ecf8e",
  rose: "#e8637d",
  violet: "#a882e8",
  slate: "#8496bd",
  teal: "#4fd1b0",
};

export const SERIES_COLORS = [
  PALETTE.blue, PALETTE.amber, PALETTE.emerald, PALETTE.rose,
  PALETTE.cyan, PALETTE.violet, PALETTE.slate, PALETTE.teal,
];

/** Common options for every chart in the RTL dashboard. */
function baseOptions(overrides = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    rtl: true,                       // tooltips + legend mirror for Arabic
    interaction: { mode: "nearest", intersect: false },
    plugins: {
      legend: {
        labels: { boxWidth: 10, boxHeight: 10, usePointStyle: true, padding: 12 },
      },
      tooltip: { rtl: true, textDirection: "rtl" },
    },
    ...overrides,
  };
}

/** Reverse x labels/datasets so time flows right-to-left visually. */
function rtlX(data) {
  return data;
}

/**
 * Create a line chart. Returns { canvas, update(data), destroy() }.
 * datasets: [{ label, data:[y...], color?, fill?, dashed? }]
 */
export async function lineChart(canvas, labels, datasets, options = {}) {
  const Chart = await loadChartJS();
  if (!Chart) throw new Error("chart library unavailable");
  const chart = new Chart(canvas, {
    type: "line",
    data: {
      labels,
      datasets: datasets.map((d, i) => ({
        label: d.label,
        data: d.data,
        borderColor: d.color || SERIES_COLORS[i % SERIES_COLORS.length],
        backgroundColor: (d.color || SERIES_COLORS[i % SERIES_COLORS.length]) + "33",
        fill: d.fill ?? false,
        tension: 0.32,
        borderWidth: d.borderWidth ?? 2,
        borderDash: d.dashed ? [5, 4] : undefined,
        pointRadius: d.pointRadius ?? 0,
        pointHoverRadius: 4,
        spanGaps: true,
      })),
    },
    options: baseOptions({
      scales: {
        x: { ticks: { maxTicksLimit: 9 }, grid: { display: false } },
        y: options.yMin !== undefined || options.yMax !== undefined
          ? { min: options.yMin, max: options.yMax }
          : {},
        ...(options.scales || {}),
      },
      ...options.extra,
    }),
  });
  return {
    canvas,
    update(labels2, datasets2) {
      chart.data.labels = labels2;
      chart.data.datasets.forEach((ds, i) => {
        if (datasets2[i]) ds.data = datasets2[i].data;
      });
      chart.update("none");
    },
    destroy() { chart.destroy(); },
  };
}

/** Bar chart with the same ergonomics as lineChart. */
export async function barChart(canvas, labels, datasets, options = {}) {
  const Chart = await loadChartJS();
  if (!Chart) throw new Error("chart library unavailable");
  const chart = new Chart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: datasets.map((d, i) => ({
        label: d.label,
        data: d.data,
        backgroundColor: d.color || SERIES_COLORS[i % SERIES_COLORS.length] + "cc",
        borderRadius: 5,
        maxBarThickness: 34,
        stacked: options.stacked ?? false,
      })),
    },
    options: baseOptions({
      scales: options.stacked
        ? { x: { stacked: true, grid: { display: false } },
            y: { stacked: true } }
        : { x: { grid: { display: false } } },
      ...options.extra,
    }),
  });
  return {
    canvas,
    update(labels2, datasets2) {
      chart.data.labels = labels2;
      chart.data.datasets.forEach((ds, i) => {
        if (datasets2[i]) ds.data = datasets2[i].data;
      });
      chart.update("none");
    },
    destroy() { chart.destroy(); },
  };
}

/** Doughnut chart for share-of-total visuals. */
export async function doughnutChart(canvas, labels, values, colors, options = {}) {
  const Chart = await loadChartJS();
  if (!Chart) throw new Error("chart library unavailable");
  const chart = new Chart(canvas, {
    type: "doughnut",
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: (colors || SERIES_COLORS).map((c) => c + "cc"),
        borderColor: "rgba(10,15,26,0.6)",
        borderWidth: 2,
        hoverOffset: 6,
      }],
    },
    options: baseOptions({
      cutout: "66%",
      plugins: {
        legend: { position: options.legendPosition || "bottom",
                  labels: { boxWidth: 10, usePointStyle: true, padding: 10 } },
        tooltip: { rtl: true },
      },
    }),
  });
  return {
    canvas,
    update(labels2, values2) {
      chart.data.labels = labels2;
      chart.data.datasets[0].data = values2;
      chart.update("none");
    },
    destroy() { chart.destroy(); },
  };
}

/** Chart placeholder card (shown while loading / when no data). */
export function chartShell(height = 260) {
  const wrap = document.createElement("div");
  wrap.className = "chart-box";
  wrap.style.height = `${height}px`;
  const msg = document.createElement("div");
  msg.className = "chart-empty";
  msg.textContent = "لا توجد بيانات كافية للرسم بعد";
  wrap.append(msg);
  return { wrap, canvas: null, setEmpty(text) {
    wrap.replaceChildren();
    const m = document.createElement("div");
    m.className = "chart-empty";
    m.textContent = text || "لا توجد بيانات كافية للرسم بعد";
    wrap.append(m);
  }, setCanvas() {
    wrap.replaceChildren();
    const c = document.createElement("canvas");
    c.setAttribute("role", "img");
    wrap.append(c);
    return c;
  } };
}
