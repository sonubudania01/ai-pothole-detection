const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const samplesGrid = document.getElementById("samplesGrid");
const confSlider = document.getElementById("confSlider");
const confValue = document.getElementById("confValue");
const imgszSelect = document.getElementById("imgszSelect");
const predictBtn = document.getElementById("predictBtn");
const predictBtnText = document.getElementById("predictBtnText");
const errorBanner = document.getElementById("errorBanner");
const modelStatus = document.getElementById("modelStatus");

const originalPreview = document.getElementById("originalPreview");
const originalEmpty = document.getElementById("originalEmpty");
const resultPreview = document.getElementById("resultPreview");
const resultEmpty = document.getElementById("resultEmpty");
const loadingOverlay = document.getElementById("loadingOverlay");
const downloadBtn = document.getElementById("downloadBtn");

const metricCount = document.getElementById("metricCount");
const metricMaxConf = document.getElementById("metricMaxConf");
const metricSpeed = document.getElementById("metricSpeed");
const metricDims = document.getElementById("metricDims");
const detectionsBody = document.getElementById("detectionsBody");

let selectedFile = null;
let selectedSample = null;
let previewObjectUrl = null;

function showError(msg) {
  if (!msg) {
    errorBanner.classList.add("hidden");
    errorBanner.textContent = "";
    return;
  }
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function clearResults() {
  resultPreview.classList.add("hidden");
  resultPreview.removeAttribute("src");
  resultEmpty.classList.remove("hidden");
  downloadBtn.classList.add("hidden");
  metricCount.textContent = "—";
  metricMaxConf.textContent = "—";
  metricSpeed.textContent = "—";
  metricDims.textContent = "—";
  detectionsBody.innerHTML = '<tr><td colspan="5" class="table-empty">No detections yet.</td></tr>';
}

function setSelectedFile(file) {
  selectedFile = file;
  selectedSample = null;
  document.querySelectorAll(".sample-thumb").forEach((el) => el.classList.remove("active"));

  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = URL.createObjectURL(file);
  originalPreview.src = previewObjectUrl;
  originalPreview.classList.remove("hidden");
  originalEmpty.classList.add("hidden");
  predictBtn.disabled = false;
  showError("");
  clearResults();
}

function setSelectedSample(sample, buttonEl) {
  selectedFile = null;
  selectedSample = sample.filename;
  fileInput.value = "";
  document.querySelectorAll(".sample-thumb").forEach((el) => el.classList.remove("active"));
  buttonEl.classList.add("active");

  originalPreview.src = sample.url;
  originalPreview.classList.remove("hidden");
  originalEmpty.classList.add("hidden");
  predictBtn.disabled = false;
  showError("");
  clearResults();
}

async function runPrediction() {
  if (!selectedFile && !selectedSample) return;

  showError("");
  predictBtn.disabled = true;
  predictBtnText.textContent = "Detecting...";
  loadingOverlay.classList.remove("hidden");

  const formData = new FormData();
  if (selectedFile) {
    formData.append("image", selectedFile);
  } else if (selectedSample) {
    formData.append("sample", selectedSample);
  }
  formData.append("conf", confSlider.value);
  formData.append("imgsz", imgszSelect.value);

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    resultPreview.src = data.annotated_image;
    resultPreview.classList.remove("hidden");
    resultEmpty.classList.add("hidden");

    downloadBtn.href = data.annotated_image;
    downloadBtn.download = `pothole_${data.filename.replace(/\.[^.]+$/, "")}.png`;
    downloadBtn.classList.remove("hidden");

    metricCount.textContent = String(data.count);
    metricSpeed.textContent = `${data.inference_ms} ms`;
    metricDims.textContent = `${data.width} × ${data.height}`;

    if (data.detections.length > 0) {
      const maxConf = Math.max(...data.detections.map((d) => d.confidence));
      metricMaxConf.textContent = `${(maxConf * 100).toFixed(1)}%`;

      detectionsBody.innerHTML = data.detections
        .map(
          (det) => `
          <tr>
            <td>${det.id}</td>
            <td><span class="badge-pothole">${det.label}</span></td>
            <td>${(det.confidence * 100).toFixed(1)}%</td>
            <td>[${det.bbox.join(", ")}]</td>
            <td>${det.area_pct}%</td>
          </tr>`
        )
        .join("");
    } else {
      metricMaxConf.textContent = "0%";
      detectionsBody.innerHTML =
        '<tr><td colspan="5" class="table-empty">No potholes detected at this confidence threshold. Try lowering confidence.</td></tr>';
    }
  } catch (err) {
    showError(err.message || "Unexpected error while running inference.");
  } finally {
    loadingOverlay.classList.add("hidden");
    predictBtn.disabled = false;
    predictBtnText.textContent = "Detect Potholes";
  }
}

async function init() {
  try {
    const healthResp = await fetch("/api/health");
    const health = await healthResp.json();
    if (health.status === "ok") {
      modelStatus.textContent = `Model Ready (${health.device.toUpperCase()})`;
    } else {
      throw new Error("Model unavailable");
    }
  } catch {
    modelStatus.textContent = "Model Offline";
    modelStatus.classList.add("error");
  }

  try {
    const samplesResp = await fetch("/api/samples");
    const { samples } = await samplesResp.json();
    samples.forEach((sample, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-thumb";
      btn.title = `Load sample ${idx + 1}`;
      btn.innerHTML = `<img src="${sample.url}" alt="Road sample ${idx + 1}" />`;
      btn.addEventListener("click", () => {
        setSelectedSample(sample, btn);
        runPrediction();
      });
      samplesGrid.appendChild(btn);
    });
  } catch {
    samplesGrid.innerHTML = '<span class="drop-hint">No samples available</span>';
  }
}

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
});

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) {
    setSelectedFile(fileInput.files[0]);
  }
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    setSelectedFile(e.dataTransfer.files[0]);
  }
});

predictBtn.addEventListener("click", runPrediction);

init();
