document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("prediction-form");
  const errorBox = document.getElementById("form-error");
  const predictBtn = document.getElementById("btn-predict");

  const btnPotable = document.getElementById("btn-preset-potable");
  const btnNonPotable = document.getElementById("btn-preset-nonpotable");
  const btnClear = document.getElementById("btn-clear-form");

  const resultPlaceholder = document.getElementById("result-placeholder");
  const resultContent = document.getElementById("result-content");
  const resultStatusBox = document.getElementById("result-status-box");
  const resultTag = document.getElementById("result-tag");
  const resultLabel = document.getElementById("result-label");
  const resultModel = document.getElementById("result-model");
  const resultDisclaimer = document.getElementById("result-disclaimer");

  const probPotableText = document.getElementById("prob-potable-text");
  const probPotableBar = document.getElementById("prob-potable-bar");
  const probNonPotableText = document.getElementById("prob-nonpotable-text");
  const probNonPotableBar = document.getElementById("prob-nonpotable-bar");

  let cachedMetrics = null;

  function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function fillForm(values) {
    if (!values) return;
    clearError();
    Object.entries(values).forEach(([key, val]) => {
      const input = form.elements[key];
      if (input) {
        input.value = val;
      }
    });
  }

  function renderResult(data) {
    resultPlaceholder.classList.add("hidden");
    resultContent.classList.remove("hidden");

    const isPotable = data.prediction === 1;
    resultStatusBox.classList.remove("is-potable", "is-nonpotable");
    resultStatusBox.classList.add(isPotable ? "is-potable" : "is-nonpotable");

    resultTag.textContent = isPotable ? "Potability = 1" : "Potability = 0";
    resultLabel.textContent = data.label;
    resultModel.textContent = data.best_model;
    resultDisclaimer.textContent = data.disclaimer;

    probPotableText.textContent = `${data.confidence_potable}%`;
    probPotableBar.style.width = `${data.confidence_potable}%`;

    probNonPotableText.textContent = `${data.confidence_non_potable}%`;
    probNonPotableBar.style.width = `${data.confidence_non_potable}%`;
  }

  function populateMetricsDashboard(metrics) {
    cachedMetrics = metrics;

    const bestModel = metrics.best_model;
    const bestStats = metrics.models[bestModel];
    const ds = metrics.dataset;

    document.getElementById("active-model-name").textContent = bestModel;
    document.getElementById("kpi-total-rows").textContent = ds.total_rows.toLocaleString();
    document.getElementById("kpi-split-note").textContent =
      `${ds.train_rows.toLocaleString()} train / ${ds.test_rows.toLocaleString()} test`;

    const c0 = ds.class_counts.non_potable_0;
    const c1 = ds.class_counts.potable_1;
    const pct0 = ((c0 / ds.total_rows) * 100).toFixed(1);
    const pct1 = ((c1 / ds.total_rows) * 100).toFixed(1);
    document.getElementById("kpi-class-balance").textContent = `${pct0}% / ${pct1}%`;

    document.getElementById("kpi-best-model").textContent = bestModel;
    document.getElementById("kpi-best-f1").textContent =
      `F1: ${(bestStats.f1_score * 100).toFixed(2)}% | Acc: ${(bestStats.accuracy * 100).toFixed(2)}%`;
    document.getElementById("importance-model-title").textContent = bestModel;

    // Update field range hints from actual dataset stats
    Object.entries(metrics.feature_stats || {}).forEach(([col, stats]) => {
      const hintEl = document.querySelector(`[data-hint-for="${col}"]`);
      if (hintEl) {
        hintEl.textContent = `Dataset range: ${stats.min} – ${stats.max} (median ${stats.median})`;
      }
    });

    // Populate metrics table
    const tbody = document.getElementById("metrics-table-body");
    tbody.innerHTML = "";
    Object.entries(metrics.models).forEach(([name, m]) => {
      const [[tn, fp], [fn, tp]] = m.confusion_matrix;
      const tr = document.createElement("tr");
      if (name === bestModel) {
        tr.classList.add("best-row");
      }
      tr.innerHTML = `
        <td>${name}${name === bestModel ? '<span class="best-pill">Selected</span>' : ""}</td>
        <td>${(m.accuracy * 100).toFixed(2)}%</td>
        <td>${(m.precision * 100).toFixed(2)}%</td>
        <td>${(m.recall * 100).toFixed(2)}%</td>
        <td>${(m.f1_score * 100).toFixed(2)}%</td>
        <td>TN=${tn}, FP=${fp}, FN=${fn}, TP=${tp}</td>
      `;
      tbody.appendChild(tr);
    });

    renderCharts(metrics);
  }

  function renderCharts(metrics) {
    if (typeof Chart === "undefined") {
      return;
    }

    const modelNames = Object.keys(metrics.models);
    const accuracies = modelNames.map((n) => +(metrics.models[n].accuracy * 100).toFixed(2));
    const precisions = modelNames.map((n) => +(metrics.models[n].precision * 100).toFixed(2));
    const recalls = modelNames.map((n) => +(metrics.models[n].recall * 100).toFixed(2));
    const f1s = modelNames.map((n) => +(metrics.models[n].f1_score * 100).toFixed(2));

    const compCtx = document.getElementById("modelComparisonChart");
    if (compCtx) {
      new Chart(compCtx, {
        type: "bar",
        data: {
          labels: modelNames,
          datasets: [
            { label: "Accuracy (%)", data: accuracies, backgroundColor: "#0d7377" },
            { label: "Precision (%)", data: precisions, backgroundColor: "#329d9c" },
            { label: "Recall (%)", data: recalls, backgroundColor: "#f4a261" },
            { label: "F1-Score (%)", data: f1s, backgroundColor: "#264653" },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { beginAtZero: true, max: 100, title: { display: true, text: "Score (%)" } },
          },
          plugins: {
            legend: { position: "bottom" },
          },
        },
      });
    }

    const bestImportance = metrics.models[metrics.best_model].feature_importance || {};
    const featureLabels = Object.keys(bestImportance);
    const featureScores = Object.values(bestImportance).map((v) => +(v * 100).toFixed(2));

    const impCtx = document.getElementById("featureImportanceChart");
    if (impCtx) {
      new Chart(impCtx, {
        type: "bar",
        data: {
          labels: featureLabels,
          datasets: [
            {
              label: "Importance (%)",
              data: featureScores,
              backgroundColor: "#0d7377",
              borderRadius: 6,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { beginAtZero: true, title: { display: true, text: "Relative Importance (%)" } },
          },
          plugins: {
            legend: { display: false },
          },
        },
      });
    }
  }

  // Load initial dashboard metrics
  fetch("/api/metrics")
    .then((res) => {
      if (!res.ok) throw new Error("Failed to load model metrics.");
      return res.json();
    })
    .then(populateMetricsDashboard)
    .catch((err) => {
      console.error(err);
      document.getElementById("active-model-name").textContent = "Unavailable";
    });

  // Preset buttons
  btnPotable.addEventListener("click", () => {
    if (cachedMetrics?.sample_presets?.potable_sample) {
      fillForm(cachedMetrics.sample_presets.potable_sample);
    }
  });

  btnNonPotable.addEventListener("click", () => {
    if (cachedMetrics?.sample_presets?.non_potable_sample) {
      fillForm(cachedMetrics.sample_presets.non_potable_sample);
    }
  });

  btnClear.addEventListener("click", () => {
    form.reset();
    clearError();
    resultContent.classList.add("hidden");
    resultPlaceholder.classList.remove("hidden");
  });

  // Prediction form submit
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError();

    const featureNames = [
      "ph",
      "Hardness",
      "Solids",
      "Chloramines",
      "Sulfate",
      "Conductivity",
      "Organic_carbon",
      "Trihalomethanes",
      "Turbidity",
    ];

    const payload = {};
    for (const name of featureNames) {
      const rawValue = form.elements[name].value.trim();
      if (rawValue === "") {
        showError(`Please enter a value for ${name}.`);
        form.elements[name].focus();
        return;
      }
      const num = Number(rawValue);
      if (!Number.isFinite(num)) {
        showError(`${name} must be a valid number.`);
        form.elements[name].focus();
        return;
      }
      if (name === "ph" && (num < 0 || num > 14)) {
        showError("pH must be between 0 and 14.");
        form.elements[name].focus();
        return;
      }
      if (name !== "ph" && num < 0) {
        showError(`${name} cannot be negative.`);
        form.elements[name].focus();
        return;
      }
      payload[name] = num;
    }

    predictBtn.disabled = true;
    predictBtn.textContent = "Analyzing...";

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) {
        showError(data.error || "Prediction failed. Please check your inputs.");
        return;
      }
      renderResult(data);
    } catch (err) {
      showError("Could not reach the Flask server. Please verify the server is running.");
    } finally {
      predictBtn.disabled = false;
      predictBtn.textContent = "Predict Potability";
    }
  });
});
