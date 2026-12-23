(() => {
  const root = document.querySelector("[data-analytics-root]");
  if (!root) return;

  const chartConfigs = {
    categories: { canvas: "category-chart", empty: "No categorized emails yet." },
    priorities: { canvas: "priority-chart", empty: "No priority labels yet." },
    processing: { canvas: "processing-chart", empty: "No processing records yet." },
    trend: { canvas: "trend-chart", empty: "No recent email activity." },
    departments: { canvas: "department-chart", empty: "No routed emails yet." },
  };
  const palette = ["#00c2ff", "#7befff", "#007ea7", "#5dd6f5", "#164e63", "#38bdf8", "#0891b2", "#91bac8"];
  const priorityPalette = {
    Critical: "#7befff",
    High: "#00c2ff",
    Medium: "#007ea7",
    Low: "#91bac8",
  };
  const charts = {};
  const notice = root.querySelector("[data-analytics-notice]");
  const refreshButton = root.querySelector("[data-chart-refresh]");
  let pendingRequest;

  function chartThemeColors() {
    const styles = window.getComputedStyle(document.documentElement);
    return {
      text: styles.getPropertyValue("--chart-text").trim() || "#91bac8",
      grid: styles.getPropertyValue("--chart-grid").trim() || "#003e5c",
      surface: styles.getPropertyValue("--surface").trim() || "#ffffff",
      tooltipBackground: styles.getPropertyValue("--chart-tooltip-bg").trim() || "#101828",
      tooltipText: styles.getPropertyValue("--chart-tooltip-text").trim() || "#ffffff",
      border: styles.getPropertyValue("--border-color").trim() || "#eaecf0",
    };
  }

  function applyChartTheme() {
    if (!window.Chart) return;
    const colors = chartThemeColors();
    Chart.defaults.color = colors.text;
    Chart.defaults.plugins.legend.labels.color = colors.text;
    Chart.defaults.plugins.tooltip.backgroundColor = colors.tooltipBackground;
    Chart.defaults.plugins.tooltip.titleColor = colors.tooltipText;
    Chart.defaults.plugins.tooltip.bodyColor = colors.tooltipText;
    Chart.defaults.plugins.tooltip.borderColor = colors.border;
    Chart.defaults.plugins.tooltip.borderWidth = 1;

    Object.values(charts).forEach((chart) => {
      chart.options.color = colors.text;
      chart.options.plugins.legend = chart.options.plugins.legend || {};
      chart.options.plugins.legend.labels = {
        ...chart.options.plugins.legend.labels,
        color: colors.text,
      };
      chart.options.plugins.tooltip = chart.options.plugins.tooltip || {};
      chart.options.plugins.tooltip = {
        ...chart.options.plugins.tooltip,
        backgroundColor: colors.tooltipBackground,
        titleColor: colors.tooltipText,
        bodyColor: colors.tooltipText,
        borderColor: colors.border,
        borderWidth: 1,
      };
      Object.values(chart.options.scales || {}).forEach((scale) => {
        scale.ticks = { ...scale.ticks, color: colors.text };
        if (scale.grid && scale.grid.display !== false) {
          scale.grid = { ...scale.grid, color: colors.grid };
        }
        if (scale.border) scale.border = { ...scale.border, color: colors.grid };
      });
      if (chart.config.type === "doughnut") {
        chart.data.datasets.forEach((dataset) => {
          dataset.borderColor = colors.surface;
        });
      }
      chart.update("none");
    });
  }

  function currentFilterQuery() {
    const form = document.querySelector("[data-dashboard-filter-form]");
    if (!form) return "";
    const params = new URLSearchParams(new FormData(form));
    for (const [key, value] of [...params.entries()]) {
      if (!value) params.delete(key);
    }
    if (params.get("date_range") !== "custom") {
      params.delete("date_from");
      params.delete("date_to");
    }
    return params.toString();
  }

  function applyChartFilter(name, value) {
    const field = document.querySelector(`[data-dashboard-filter-form] [name="${name}"]`);
    if (!field) return;
    field.value = value;
    field.dispatchEvent(new Event("change", { bubbles: true }));
  }

  if (window.Chart) {
    Chart.defaults.font.family = 'Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    applyChartTheme();
  }
  window.addEventListener("app:themechange", applyChartTheme);

  function setEmptyState(key, message) {
    const config = chartConfigs[key];
    const canvas = document.getElementById(config.canvas);
    const empty = root.querySelector(`[data-chart-empty="${key}"]`);
    if (charts[key]) {
      charts[key].destroy();
      delete charts[key];
    }
    canvas.hidden = true;
    empty.textContent = message || config.empty;
    empty.hidden = false;
  }

  function createChart(key, config) {
    const canvas = document.getElementById(chartConfigs[key].canvas);
    const empty = root.querySelector(`[data-chart-empty="${key}"]`);
    if (charts[key]) charts[key].destroy();
    canvas.hidden = false;
    empty.hidden = true;
    charts[key] = new Chart(canvas, config);
  }

  function renderCategoryChart(rows) {
    const total = rows.reduce((sum, row) => sum + row.count, 0);
    if (!total) return setEmptyState("categories");
    const theme = chartThemeColors();
    createChart("categories", {
      type: "doughnut",
      data: {
        labels: rows.map((row) => row.label),
        datasets: [{
          data: rows.map((row) => row.count),
          backgroundColor: palette,
          borderColor: theme.surface,
          borderWidth: 3,
          hoverOffset: 5,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "68%",
        animation: false,
        plugins: {
          legend: {
            position: "bottom",
            labels: { usePointStyle: true, pointStyle: "circle", boxWidth: 7, padding: 13, font: { size: 9 } },
          },
        },
        onClick: (_event, elements) => {
          if (elements.length) applyChartFilter("category", rows[elements[0].index].label);
        },
      },
    });
  }

  function renderPriorityChart(rows) {
    if (!rows.some((row) => row.count)) return setEmptyState("priorities");
    const theme = chartThemeColors();
    createChart("priorities", {
      type: "bar",
      data: {
        labels: rows.map((row) => row.label),
        datasets: [{
          data: rows.map((row) => row.count),
          backgroundColor: rows.map((row) => priorityPalette[row.label] || "#91bac8"),
          borderRadius: 5,
          maxBarThickness: 28,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { display: false } },
        onClick: (_event, elements) => {
          if (elements.length) applyChartFilter("priority", rows[elements[0].index].label);
        },
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: theme.text, font: { size: 9 } } },
          y: { beginAtZero: true, grid: { color: theme.grid }, border: { display: false }, ticks: { color: theme.text, precision: 0, font: { size: 9 } } },
        },
      },
    });
  }

  function renderTrendChart(rows) {
    if (!rows.some((row) => row.received || row.processed)) return setEmptyState("trend");
    const theme = chartThemeColors();
    const labels = rows.map((row) => new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" }).format(new Date(`${row.date}T00:00:00`)));
    createChart("trend", {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Received",
            data: rows.map((row) => row.received),
            borderColor: "#00c2ff",
            backgroundColor: "rgb(0 194 255 / 12%)",
            fill: true,
            tension: 0.32,
            pointRadius: 2,
            pointHoverRadius: 4,
          },
          {
            label: "Completed emails",
            data: rows.map((row) => row.processed),
            borderColor: "#7befff",
            backgroundColor: "transparent",
            tension: 0.32,
            pointRadius: 2,
            pointHoverRadius: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
          legend: { position: "bottom", labels: { usePointStyle: true, pointStyle: "circle", boxWidth: 7, padding: 14, font: { size: 9 } } },
        },
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: theme.text, maxTicksLimit: 7, font: { size: 9 } } },
          y: { beginAtZero: true, grid: { color: theme.grid }, border: { display: false }, ticks: { color: theme.text, precision: 0, font: { size: 9 } } },
        },
      },
    });
  }

  function renderProcessingChart(rows) {
    if (!rows.some((row) => row.count)) return setEmptyState("processing");
    const theme = chartThemeColors();
    createChart("processing", {
      type: "doughnut",
      data: {
        labels: rows.map((row) => row.label),
        datasets: [{
          data: rows.map((row) => row.count),
          backgroundColor: ["#91bac8", "#007ea7", "#00c2ff", "#38bdf8", "#7befff"],
          borderColor: theme.surface,
          borderWidth: 3,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "68%",
        animation: false,
        plugins: {
          legend: {
            position: "bottom",
            labels: { usePointStyle: true, pointStyle: "circle", boxWidth: 7, padding: 13, font: { size: 9 } },
          },
        },
        onClick: (_event, elements) => {
          if (elements.length) {
            applyChartFilter("processing_status", rows[elements[0].index].label);
          }
        },
      },
    });
  }

  function renderDepartmentChart(rows) {
    if (!rows.some((row) => row.count)) return setEmptyState("departments");
    const theme = chartThemeColors();
    createChart("departments", {
      type: "bar",
      data: {
        labels: rows.map((row) => row.label),
        datasets: [{
          data: rows.map((row) => row.count),
          backgroundColor: "#00c2ff",
          borderRadius: 4,
          maxBarThickness: 19,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { display: false } },
        onClick: (_event, elements) => {
          if (elements.length) applyChartFilter("department", rows[elements[0].index].label);
        },
        scales: {
          x: { beginAtZero: true, grid: { color: theme.grid }, border: { display: false }, ticks: { color: theme.text, precision: 0, font: { size: 9 } } },
          y: { grid: { display: false }, border: { display: false }, ticks: { color: theme.text, font: { size: 9 } } },
        },
      },
    });
  }

  function render(data) {
    renderCategoryChart(data.categories);
    renderPriorityChart(data.priorities);
    renderProcessingChart(data.processing_statuses);
    renderTrendChart(data.trend);
    renderDepartmentChart(data.departments);

    notice.textContent = data.notice || "Charts reflect values stored in this SQLite database.";
  }

  async function load(query = currentFilterQuery()) {
    if (refreshButton) refreshButton.disabled = true;
    pendingRequest?.abort();
    pendingRequest = new AbortController();
    try {
      const separator = root.dataset.apiUrl.includes("?") ? "&" : "?";
      const response = await fetch(
        `${root.dataset.apiUrl}${query ? `${separator}${query}` : ""}`,
        {
        headers: { Accept: "application/json" },
          signal: pendingRequest.signal,
        },
      );
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Analytics could not be loaded.");
      if (!window.Chart) throw new Error("Chart.js could not be loaded. Check your network connection.");
      render(data);
    } catch (error) {
      if (error.name === "AbortError") return;
      notice.textContent = error.message;
      Object.keys(chartConfigs).forEach((key) => setEmptyState(key, "Unable to load chart data."));
    } finally {
      if (refreshButton) refreshButton.disabled = false;
    }
  }

  refreshButton?.addEventListener("click", () => load());
  window.addEventListener("dashboard:filters-change", (event) => {
    load(event.detail?.query || "");
  });
  load();
})();
