/* ==========================================================================
   NEUROFUSION DASHBOARD JAVASCRIPT
   Interactive Data Exploration, Dynamic Charting & Visual Inspection
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  // 1. Initialize Lucide Icons if available
  if (window.lucide) {
    window.lucide.createIcons();
  }

  // 1b. Initialize KaTeX math rendering if available
  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
      ],
      throwOnError: false,
    });
  }

  // 2. Mobile Menu Toggle
  const menuToggle = document.getElementById("menuToggle");
  const sidebar = document.getElementById("appSidebar");
  if (menuToggle && sidebar) {
    menuToggle.addEventListener("click", () => {
      sidebar.classList.toggle("open");
    });
  }

  // 3. Modal Image Inspection Handlers
  window.openModal = function (title, imgSrc, subtitle = "") {
    const modal = document.getElementById("globalModal");
    const modalTitle = document.getElementById("modalTitle");
    const modalSubtitle = document.getElementById("modalSubtitle");
    const modalImg = document.getElementById("modalImg");

    if (modal && modalTitle && modalImg) {
      modalTitle.innerText = title;
      if (modalSubtitle) modalSubtitle.innerText = subtitle;
      modalImg.src = imgSrc;
      modal.classList.add("active");
    }
  };

  window.closeModal = function () {
    const modal = document.getElementById("globalModal");
    if (modal) {
      modal.classList.remove("active");
    }
  };

  // Close modal on escape key or outside click
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") window.closeModal();
  });

  const modalOverlay = document.getElementById("globalModal");
  if (modalOverlay) {
    modalOverlay.addEventListener("click", (e) => {
      if (e.target === modalOverlay) window.closeModal();
    });
  }

  // 4. Page Specific Initializers
  initOverviewCharts();
  initEEGViewer();
  initMRIGallery();
  initFusionPlayground();
});

/* ==========================================================================
   OVERVIEW PAGE CHARTS
   ========================================================================== */
function initOverviewCharts() {
  const eegDonutCanvas = document.getElementById("eegDonutChart");
  const mriDonutCanvas = document.getElementById("mriDonutChart");

  if (eegDonutCanvas && window.Chart) {
    new Chart(eegDonutCanvas, {
      type: "doughnut",
      data: {
        labels: ["Normal", "Seizure-like", "Artifact-like"],
        datasets: [
          {
            data: [240, 240, 240],
            backgroundColor: ["#0284c7", "#ef4444", "#8b5cf6"],
            borderWidth: 2,
            borderColor: "#ffffff",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 12 } } },
          tooltip: {
            callbacks: {
              label: (ctx) => ` ${ctx.label}: ${ctx.raw} samples (33.3%)`,
            },
          },
        },
        cutout: "68%",
      },
    });
  }

  if (mriDonutCanvas && window.Chart) {
    new Chart(mriDonutCanvas, {
      type: "doughnut",
      data: {
        labels: ["Normal", "Glioma-like", "Meningioma-like", "Pituitary-like"],
        datasets: [
          {
            data: [200, 200, 200, 200],
            backgroundColor: ["#10b981", "#ef4444", "#3b82f6", "#a855f7"],
            borderWidth: 2,
            borderColor: "#ffffff",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 12 } } },
          tooltip: {
            callbacks: {
              label: (ctx) => ` ${ctx.label}: ${ctx.raw} images (25.0%)`,
            },
          },
        },
        cutout: "68%",
      },
    });
  }
}

/* ==========================================================================
   EEG INTERACTIVE VIEWER
   ========================================================================== */
let eegChartInstance = null;

function initEEGViewer() {
  const eegCanvas = document.getElementById("interactiveEEGCanvas");
  const sampleSelect = document.getElementById("eegSampleSelect");
  const channelCheckboxes = document.querySelectorAll(".eeg-channel-toggle");

  if (!eegCanvas || !sampleSelect) return;

  function loadSample(sampleId) {
    fetch(`/api/eeg/sample/${sampleId}`)
      .then((res) => res.json())
      .then((data) => {
        if (!data.success) {
          console.error("Failed to load sample:", data.error);
          return;
        }

        const timeLabels = data.time.map((t) => t.toFixed(2));
        const colors = ["#0284c7", "#f97316", "#10b981", "#ef4444"];
        
        const datasets = data.channels.map((chData, idx) => ({
          label: `Lead ${idx + 1}`,
          data: chData,
          borderColor: colors[idx],
          borderWidth: 1.2,
          pointRadius: 0,
          tension: 0.1,
          hidden: !document.getElementById(`chToggle${idx + 1}`)?.checked,
        }));

        if (eegChartInstance) {
          eegChartInstance.destroy();
        }

        // Update class badge
        const badge = document.getElementById("currentSampleBadge");
        if (badge) {
          badge.innerText = `Sample #${sampleId} • Class: ${data.class_name.toUpperCase()}`;
          badge.className = `metric-pill ${
            data.class_name === "normal"
              ? "green"
              : data.class_name === "seizure_like"
              ? "violet"
              : "blue"
          }`;
        }

        eegChartInstance = new Chart(eegCanvas, {
          type: "line",
          data: {
            labels: timeLabels,
            datasets: datasets,
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            interaction: { mode: "index", intersect: false },
            scales: {
              x: {
                title: { display: true, text: "Time (seconds) @ 128 Hz", font: { size: 11 } },
                ticks: { maxTicksLimit: 10 },
                grid: { color: "#f1f5f9" },
              },
              y: {
                title: { display: true, text: "Normalized Amplitude (a.u.)", font: { size: 11 } },
                grid: { color: "#f1f5f9" },
              },
            },
            plugins: {
              legend: { position: "top", labels: { boxWidth: 12 } },
              tooltip: {
                callbacks: {
                  title: (items) => `Time: ${items[0].label}s`,
                },
              },
            },
          },
        });

        // Live PyTorch Model Prediction
        fetch(`/api/eeg/predict/${sampleId}`)
          .then((res) => res.json())
          .then((pred) => {
            if (!pred.success) return;
            const trueEl = document.getElementById("eegTrueLabel");
            const predEl = document.getElementById("eegPredLabel");
            const confEl = document.getElementById("eegPredConfidence");
            const latEl = document.getElementById("eegPredLatency");
            const barsEl = document.getElementById("eegProbBars");

            if (trueEl) trueEl.innerText = pred.true_class.replace("_", " ").toUpperCase();
            if (predEl) {
              predEl.innerText = pred.predicted_class.replace("_", " ").toUpperCase();
              predEl.style.color = pred.is_correct ? "#059669" : "#dc2626";
            }
            if (confEl) {
              confEl.innerText = `${(pred.confidence * 100).toFixed(2)}%`;
              confEl.style.color = pred.is_correct ? "#059669" : "#dc2626";
            }
            if (latEl) latEl.innerText = `CPU Latency: ${pred.latency_ms} ms`;

            if (barsEl && pred.probabilities) {
              barsEl.innerHTML = Object.entries(pred.probabilities)
                .map(([cls, prob]) => {
                  const pct = (prob * 100).toFixed(1);
                  return `
                    <div style="flex: 1; background: white; border: 1px solid var(--border-default); border-radius: 4px; padding: 6px 8px;">
                      <div style="display:flex; justify-content:space-between; margin-bottom: 3px;">
                        <span>${cls.replace("_", " ")}</span>
                        <span style="font-weight:700;">${pct}%</span>
                      </div>
                      <div style="height: 6px; background: #e2e8f0; border-radius: 3px; overflow: hidden;">
                        <div style="width: ${pct}%; height: 100%; background: var(--primary);"></div>
                      </div>
                    </div>
                  `;
                })
                .join("");
            }
          })
          .catch((err) => console.error("Error predicting EEG sample:", err));
      })
      .catch((err) => console.error("Error fetching EEG sample:", err));
  }

  sampleSelect.addEventListener("change", (e) => {
    loadSample(e.target.value);
  });

  channelCheckboxes.forEach((cb) => {
    cb.addEventListener("change", () => {
      const chIdx = parseInt(cb.dataset.channel, 10);
      if (eegChartInstance && eegChartInstance.data.datasets[chIdx]) {
        eegChartInstance.data.datasets[chIdx].hidden = !cb.checked;
        eegChartInstance.update();
      }
    });
  });

  // Initial load
  loadSample(sampleSelect.value || 0);
}

/* ==========================================================================
   MRI INTERACTIVE GALLERY
   ========================================================================== */
function initMRIGallery() {
  const galleryGrid = document.getElementById("mriGalleryGrid");
  const filterButtons = document.querySelectorAll(".mri-filter-btn");

  if (!galleryGrid) return;

  function loadGallery(filterClass = "all") {
    galleryGrid.innerHTML = `
      <div style="grid-column: 1/-1; padding: 30px; text-align: center; color: var(--text-muted);">
        <div style="font-size: 14px;">Loading synthetic MRI images...</div>
      </div>
    `;

    fetch(`/api/mri/images?filter=${filterClass}&limit=32`)
      .then((res) => res.json())
      .then((data) => {
        if (!data.success || !data.images.length) {
          galleryGrid.innerHTML = `<div style="grid-column: 1/-1; padding: 20px; text-align: center;">No images found.</div>`;
          return;
        }

        galleryGrid.innerHTML = "";
        data.images.forEach((img) => {
          const card = document.createElement("div");
          card.className = "mri-thumb-card";
          
          let badgeCls = "badge-normal";
          if (img.label === "glioma_like") badgeCls = "badge-glioma";
          else if (img.label === "meningioma_like") badgeCls = "badge-meningioma";
          else if (img.label === "pituitary_like") badgeCls = "badge-pituitary";

          card.innerHTML = `
            <img src="/mri-images/${img.image_name}" alt="${img.image_name}" loading="lazy">
            <div class="mri-thumb-name">${img.image_name}</div>
            <span class="mri-thumb-badge ${badgeCls}">${img.label.replace("_like", "")}</span>
          `;

          card.addEventListener("click", () => {
            inspectMRIImage(img.image_name, img.label);
          });

          galleryGrid.appendChild(card);
        });
      })
      .catch((err) => {
        galleryGrid.innerHTML = `<div style="color: var(--danger); padding: 20px;">Failed to load images.</div>`;
        console.error(err);
      });
  }

  filterButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      filterButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadGallery(btn.dataset.class);
    });
  });

  // Initial load
  loadGallery("all");
}

function inspectMRIImage(imageName, label) {
  Promise.all([
    fetch(`/api/mri/image-stats/${imageName}`).then((r) => r.json()).catch(() => ({ success: false })),
    fetch(`/api/mri/predict/${imageName}`).then((r) => r.json()).catch(() => ({ success: false })),
  ]).then(([stats, pred]) => {
    let subtitle = `Ground Truth: ${label.replace("_like", "").toUpperCase()} • 128×128 Grayscale`;
    if (stats.success) {
      subtitle += ` • Dynamic Range: [${stats.min}, ${stats.max}] • Mean: ${stats.mean.toFixed(1)} (σ=${stats.std.toFixed(1)})`;
    }
    if (pred.success) {
      subtitle += `\n[Live CNN Prediction: ${pred.predicted_class.replace("_like", "").toUpperCase()} (${(pred.confidence * 100).toFixed(1)}% Confidence, CPU Latency: ${pred.latency_ms} ms)]`;
    }
    window.openModal(imageName, `/mri-images/${imageName}`, subtitle);
  });
}

/* ==========================================================================
   MULTIMODAL ADAPTIVE FUSION PLAYGROUND
   ========================================================================== */
function initFusionPlayground() {
  const btnRun = document.getElementById("btnRunFusion");
  const subjectSelect = document.getElementById("fusionSubjectSelect");
  const resultBox = document.getElementById("fusionResultBox");
  if (!btnRun || !subjectSelect || !resultBox) return;

  function runPrediction() {
    const subjectId = subjectSelect.value;
    btnRun.disabled = true;
    btnRun.innerText = "Running...";

    fetch(`/api/fusion/predict/${subjectId}`)
      .then((res) => res.json())
      .then((pred) => {
        btnRun.disabled = false;
        btnRun.innerText = "Run Inference";
        if (!pred.success) {
          alert("Inference error: " + (pred.error || "Unknown"));
          return;
        }

        const predClassEl = document.getElementById("fusionPredClass");
        const confEl = document.getElementById("fusionConfidence");
        const latEl = document.getElementById("fusionLatency");
        const barEEG = document.getElementById("fusionBarEEG");
        const barMRI = document.getElementById("fusionBarMRI");
        const txtEEG = document.getElementById("fusionTxtEEG");
        const txtMRI = document.getElementById("fusionTxtMRI");

        if (predClassEl) {
          predClassEl.innerText = pred.predicted_class.replace(/_/g, " ").toUpperCase();
          predClassEl.style.color = pred.is_correct ? "#059669" : "#dc2626";
        }
        if (confEl) {
          confEl.innerText = `${(pred.confidence * 100).toFixed(2)}%`;
        }
        if (latEl) {
          latEl.innerText = `CPU Latency: ${pred.latency_ms} ms`;
        }

        const wEEG = pred.modality_weights.eeg;
        const wMRI = pred.modality_weights.mri;
        if (barEEG) barEEG.style.width = `${(wEEG * 100).toFixed(1)}%`;
        if (barMRI) barMRI.style.width = `${(wMRI * 100).toFixed(1)}%`;
        if (txtEEG) txtEEG.innerText = `w_eeg: ${wEEG.toFixed(3)} (${(wEEG * 100).toFixed(1)}%)`;
        if (txtMRI) txtMRI.innerText = `w_mri: ${wMRI.toFixed(3)} (${(wMRI * 100).toFixed(1)}%)`;

        resultBox.style.display = "block";
      })
      .catch((err) => {
        btnRun.disabled = false;
        btnRun.innerText = "Run Inference";
        console.error("Error executing fusion inference:", err);
      });
  }

  btnRun.addEventListener("click", runPrediction);
  subjectSelect.addEventListener("change", runPrediction);

  // Run on initial load
  runPrediction();
}
