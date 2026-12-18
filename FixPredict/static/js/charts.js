/* FixPredict AI - Chart.js Rendering & Live Interactive Prediction Visuals */
window.FixPredictCharts = (function () {
  "use strict";

  const PALETTE = {
    navy: "#0f2442",
    cyan: "#06b6d4",
    blue: "#3b82f6",
    red: "#dc2626",
    amber: "#f59e0b",
    green: "#16a34a",
    slate: "#64748b",
  };

  function renderRiskGauge(canvasId, riskPercent, thresholdPercent) {
    const el = document.getElementById(canvasId);
    if (!el || typeof Chart === "undefined") return null;
    const isCritical = riskPercent >= thresholdPercent;
    const color = isCritical ? PALETTE.red : riskPercent >= thresholdPercent * 0.65 ? PALETTE.amber : PALETTE.green;

    return new Chart(el, {
      type: "doughnut",
      data: {
        labels: ["Risk", "Remaining"],
        datasets: [
          {
            data: [riskPercent, Math.max(0, 100 - riskPercent)],
            backgroundColor: [color, "#e2e8f0"],
            borderWidth: 0,
            circumference: 180,
            rotation: 270,
            cutout: "74%",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: { enabled: false },
        },
      },
    });
  }

  function renderExplanationChart(canvasId, topPos, topNeg) {
    const el = document.getElementById(canvasId);
    if (!el || typeof Chart === "undefined") return null;

    const combined = []
      .concat(topPos || [])
      .concat(topNeg || [])
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

    const labels = combined.map((d) => d.feature);
    const values = combined.map((d) => d.contribution);
    const colors = values.map((v) => (v >= 0 ? "rgba(220, 38, 38, 0.85)" : "rgba(22, 163, 74, 0.85)"));

    return new Chart(el, {
      type: "bar",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Log-Odds Contribution",
            data: values,
            backgroundColor: colors,
            borderRadius: 4,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const v = ctx.raw;
                return `${v >= 0 ? "+" : ""}${v.toFixed(4)} log-odds (${v >= 0 ? "pushes risk UP" : "pushes risk DOWN"})`;
              },
            },
          },
        },
        scales: {
          x: {
            title: { display: true, text: "Contribution (coef × transformed value)" },
            grid: { color: "rgba(148,163,184,0.2)" },
          },
        },
      },
    });
  }

  function renderForecastCurve(canvasId, forecastData) {
    const el = document.getElementById(canvasId);
    if (!el || typeof Chart === "undefined" || !forecastData) return null;

    const labels = forecastData.points.map((p) => `${p.hours}h`);
    const values = forecastData.points.map((p) => p.risk_percent);
    const threshLine = forecastData.points.map(() => Math.round(forecastData.threshold * 1000) / 10);

    return new Chart(el, {
      type: "line",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Projected Escalation Risk %",
            data: values,
            borderColor: PALETTE.cyan,
            backgroundColor: "rgba(6, 182, 212, 0.14)",
            fill: true,
            tension: 0.25,
            pointRadius: 4,
          },
          {
            label: `Alert Threshold (${threshLine[0]}%)`,
            data: threshLine,
            borderColor: PALETTE.red,
            borderDash: [6, 4],
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { min: 0, max: 100, title: { display: true, text: "Predicted Risk (%)" } },
          x: { title: { display: true, text: "Pending Hours (0-72h)" } },
        },
      },
    });
  }

  function renderRiskHistory(canvasId, historyData) {
    const el = document.getElementById(canvasId);
    if (!el || typeof Chart === "undefined" || !historyData || !historyData.length) return null;

    return new Chart(el, {
      type: "line",
      data: {
        labels: historyData.map((h) => h.date),
        datasets: [
          {
            label: "Recorded Risk %",
            data: historyData.map((h) => h.risk_percent),
            borderColor: PALETTE.navy,
            backgroundColor: "rgba(15, 36, 66, 0.12)",
            fill: true,
            tension: 0.2,
          },
          {
            label: "Threshold %",
            data: historyData.map((h) => Math.round(h.threshold * 1000) / 10),
            borderColor: PALETTE.red,
            borderDash: [5, 5],
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { min: 0, max: 100, title: { display: true, text: "Risk %" } },
        },
      },
    });
  }

  function initAnalyticsDashboard() {
    fetch("/api/analytics/summary")
      .then((r) => r.json())
      .then((data) => {
        new Chart(document.getElementById("chartNormalVsCritical"), {
          type: "doughnut",
          data: {
            labels: ["Normal (Class 0)", "Critical Escalation Risk (Class 1)"],
            datasets: [
              {
                data: [data.normal_vs_critical.normal, data.normal_vs_critical.critical],
                backgroundColor: [PALETTE.green, PALETTE.red],
              },
            ],
          },
          options: { responsive: true, maintainAspectRatio: false },
        });

        new Chart(document.getElementById("chartByCategory"), {
          type: "bar",
          data: {
            labels: data.by_category.labels,
            datasets: [
              {
                label: "Complaints",
                data: data.by_category.counts,
                backgroundColor: PALETTE.cyan,
                borderRadius: 5,
              },
            ],
          },
          options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
        });

        new Chart(document.getElementById("chartMonthlyTrends"), {
          type: "line",
          data: {
            labels: data.monthly_trends.labels,
            datasets: [
              { label: "Total Complaints", data: data.monthly_trends.total, borderColor: PALETTE.navy, tension: 0.25 },
              { label: "Critical Risk", data: data.monthly_trends.critical, borderColor: PALETTE.red, tension: 0.25 },
            ],
          },
          options: { responsive: true, maintainAspectRatio: false },
        });

        new Chart(document.getElementById("chartByBlock"), {
          type: "bar",
          data: {
            labels: data.by_block.labels,
            datasets: [
              { label: "Complaints", data: data.by_block.counts, backgroundColor: PALETTE.navy, borderRadius: 5 },
            ],
          },
          options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
        });

        new Chart(document.getElementById("chartRiskHistogram"), {
          type: "bar",
          data: {
            labels: data.risk_histogram.labels,
            datasets: [
              { label: "Complaints", data: data.risk_histogram.counts, backgroundColor: PALETTE.blue, borderRadius: 4 },
            ],
          },
          options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
        });

        new Chart(document.getElementById("chartResolutionByCat"), {
          type: "bar",
          data: {
            labels: data.resolution_by_category.labels,
            datasets: [
              {
                label: "Avg Resolution Hours",
                data: data.resolution_by_category.avg_hours,
                backgroundColor: PALETTE.amber,
                borderRadius: 5,
              },
            ],
          },
          options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
        });
      })
      .catch((err) => console.error("Analytics summary error:", err));

    fetch("/api/analytics/heatmap")
      .then((r) => r.json())
      .then((data) => {
        const container = document.getElementById("hotspotHeatmap");
        if (!container) return;
        const cols = data.categories.length + 1;
        let html = `<div class="heatmap-grid" style="grid-template-columns: 110px repeat(${data.categories.length}, minmax(88px, 1fr));">`;
        html += `<div class="fw-bold small text-muted p-2">Block \\ Cat</div>`;
        data.categories.forEach((c) => {
          html += `<div class="fw-bold small text-muted p-2 text-center">${c}</div>`;
        });
        data.matrix.forEach((row) => {
          html += `<div class="fw-semibold small d-flex align-items-center px-2">${row.block}</div>`;
          row.cells.forEach((cell) => {
            const intensity = Math.min(0.85, Math.max(0.08, cell.avg_risk / 100));
            const bg = cell.count === 0 ? "rgba(148,163,184,0.08)" : `rgba(220, 38, 38, ${intensity.toFixed(2)})`;
            const txtColor = intensity > 0.45 && cell.count > 0 ? "#ffffff" : "inherit";
            html += `<div class="heatmap-cell" style="background:${bg};color:${txtColor};">
              <div class="fw-bold">${cell.count}</div>
              <div style="font-size:0.7rem;">${cell.avg_risk}% risk</div>
            </div>`;
          });
        });
        html += "</div>";
        container.innerHTML = html;
      })
      .catch((err) => console.error("Heatmap error:", err));
  }

  function initModelMonitorCharts(metrics) {
    if (!metrics || !metrics.stratified_test_metrics) return;
    const tm = metrics.stratified_test_metrics;

    // ROC Curve
    new Chart(document.getElementById("chartRocCurve"), {
      type: "line",
      data: {
        labels: tm.roc_curve.fpr,
        datasets: [
          {
            label: `ROC Curve (AUC = ${tm.roc_auc})`,
            data: tm.roc_curve.tpr,
            borderColor: PALETTE.cyan,
            fill: false,
            tension: 0.15,
            pointRadius: 1.5,
          },
          {
            label: "Random Baseline",
            data: tm.roc_curve.fpr,
            borderColor: PALETTE.slate,
            borderDash: [4, 4],
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { title: { display: true, text: "False Positive Rate" } },
          y: { min: 0, max: 1, title: { display: true, text: "True Positive Rate" } },
        },
      },
    });

    // PR Curve
    new Chart(document.getElementById("chartPrCurve"), {
      type: "line",
      data: {
        labels: tm.pr_curve.recall,
        datasets: [
          {
            label: `PR Curve (AP = ${tm.pr_auc})`,
            data: tm.pr_curve.precision,
            borderColor: PALETTE.navy,
            fill: false,
            tension: 0.15,
            pointRadius: 1.5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { title: { display: true, text: "Recall" } },
          y: { min: 0, max: 1, title: { display: true, text: "Precision" } },
        },
      },
    });

    // Calibration Curve
    new Chart(document.getElementById("chartCalibrationCurve"), {
      type: "line",
      data: {
        labels: tm.calibration_curve.prob_pred,
        datasets: [
          {
            label: `Calibrated Model (Brier = ${tm.brier_score})`,
            data: tm.calibration_curve.prob_true,
            borderColor: PALETTE.green,
            tension: 0.2,
            pointRadius: 4,
          },
          {
            label: "Perfectly Calibrated",
            data: tm.calibration_curve.prob_pred,
            borderColor: PALETTE.slate,
            borderDash: [4, 4],
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { title: { display: true, text: "Mean Predicted Probability" } },
          y: { min: 0, max: 1, title: { display: true, text: "Observed Positive Fraction" } },
        },
      },
    });

    // Interactive threshold slider trade-off preview using PR curve thresholds
    const slider = document.getElementById("thresholdSlider");
    const threshOut = document.getElementById("thresholdDisplay");
    const tradeOut = document.getElementById("thresholdTradeoffPreview");
    if (slider && threshOut && tradeOut) {
      const updateTradeoff = function () {
        const t = parseFloat(slider.value);
        threshOut.textContent = t.toFixed(2);
        const thresholds = tm.pr_curve.thresholds || [];
        let bestIdx = 0;
        let bestDiff = Infinity;
        thresholds.forEach((th, i) => {
          const d = Math.abs(th - t);
          if (d < bestDiff) {
            bestDiff = d;
            bestIdx = i;
          }
        });
        const estP = tm.pr_curve.precision[bestIdx] ?? tm.precision;
        const estR = tm.pr_curve.recall[bestIdx] ?? tm.recall;
        tradeOut.textContent = `Estimated Test Trade-off -> Precision: ${(estP * 100).toFixed(1)}% | Recall: ${(estR * 100).toFixed(1)}%`;
      };
      slider.addEventListener("input", updateTradeoff);
      updateTradeoff();
    }
  }

  return {
    renderRiskGauge,
    renderExplanationChart,
    renderForecastCurve,
    renderRiskHistory,
    initAnalyticsDashboard,
    initModelMonitorCharts,
  };
})();
