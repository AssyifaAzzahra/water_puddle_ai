
// =====================================================
// ROADVISION AI - PCR EDITION
// Flask + YOLO11n ONNX + OpenCV
// =====================================================

const $ = id => document.getElementById(id);

const STORAGE_KEY = "roadvision_pcr_history";

let selectedFile = null;
let latestResult = null;

let cameraStream = null;
let cameraTimer = null;
let cameraBusy = false;
let cameraLoopActive = false;
let cameraStartedAt = null;

let activityChart = null;
let trendChart = null;
let distributionChart = null;
let categoryChart = null;

// =====================================================
// GENERAL
// =====================================================

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[char]);
}

function getHistory() {
    try {
        return JSON.parse(localStorage.getItem(STORAGE_KEY)) || [];
    } catch {
        return [];
    }
}

function saveHistory(history) {
    localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify(history.slice(0, 100))
    );
}

function formatDate(date) {
    return new Date(date).toLocaleString("id-ID", {
        day: "2-digit",
        month: "short",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit"
    });
}

function showToast(message, error = false) {
    const toast = $("toast");
    if (!toast) return;

    $("toastMessage").textContent = message;

    toast.querySelector("i").className = error
        ? "fa-solid fa-circle-exclamation"
        : "fa-solid fa-circle-check";

    toast.classList.add("show");

    clearTimeout(showToast.timeout);

    showToast.timeout = setTimeout(() => {
        toast.classList.remove("show");
    }, 3000);
}

// =====================================================
// NAVIGATION
// =====================================================

function navigate(page) {
    document.querySelectorAll(".page").forEach(item => {
        item.classList.remove("active");
    });

    document.querySelectorAll(".nav-item").forEach(item => {
        item.classList.toggle(
            "active",
            item.dataset.page === page
        );
    });

    const target = $("page-" + page);
    if (!target) return;

    target.classList.add("active");

    const titles = {
        dashboard: "Dashboard",
        image: "Image Detection",
        camera: "Real-time Camera",
        history: "Detection History",
        analytics: "Analytics",
        settings: "Settings"
    };

    $("breadcrumb").textContent = titles[page];

    $("sidebar").classList.remove("open");

    if (page === "dashboard") updateDashboard();
    if (page === "history") renderHistory();
    if (page === "analytics") updateAnalytics();
}

document.querySelectorAll(".nav-item").forEach(button => {
    button.addEventListener("click", () => {
        navigate(button.dataset.page);
    });
});

$("menuToggle").addEventListener("click", () => {
    $("sidebar").classList.add("open");
});

$("closeSidebar").addEventListener("click", () => {
    $("sidebar").classList.remove("open");
});

document.addEventListener("click", event => {
    if (
        window.innerWidth <= 900 &&
        $("sidebar").classList.contains("open") &&
        !$("sidebar").contains(event.target) &&
        !$("menuToggle").contains(event.target)
    ) {
        $("sidebar").classList.remove("open");
    }
});

$("currentDate").textContent = new Date().toLocaleDateString(
    "id-ID",
    {
        day: "numeric",
        month: "short",
        year: "numeric"
    }
);

// =====================================================
// IMAGE UPLOAD
// =====================================================

const imageInput = $("imageInput");
const dropZone = $("dropZone");

$("browseBtn").addEventListener("click", () => {
    imageInput.click();
});

imageInput.addEventListener("change", event => {
    if (event.target.files.length) {
        selectImage(event.target.files[0]);
    }
});

dropZone.addEventListener("dragover", event => {
    event.preventDefault();
    dropZone.style.borderColor = "#004B5F";
});

dropZone.addEventListener("dragleave", () => {
    dropZone.style.borderColor = "";
});

dropZone.addEventListener("drop", event => {
    event.preventDefault();
    dropZone.style.borderColor = "";

    const file = event.dataTransfer.files[0];

    if (file) selectImage(file);
});

function selectImage(file) {
    const allowed = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ];

    if (!allowed.includes(file.type)) {
        showToast("Format gambar tidak didukung.", true);
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        showToast("Ukuran maksimal gambar 10 MB.", true);
        return;
    }

    selectedFile = file;
    latestResult = null;

    $("inputPreview").src = URL.createObjectURL(file);
    $("fileName").textContent = file.name;

    $("uploadPlaceholder").classList.add("hidden");
    $("previewWrapper").classList.remove("hidden");

    $("detectBtn").disabled = false;
    $("downloadBtn").disabled = true;

    resetDetectionResult();
}

function resetDetectionResult() {
    $("resultPreview").innerHTML = `
        <div class="empty-result">
            <i class="fa-solid fa-microscope"></i>
            <h3>Detection Result</h3>
            <p>Hasil analisis akan muncul di sini.</p>
        </div>
    `;

    $("resultStatus").textContent = "Waiting";

    $("resultTotal").textContent = "0";
    $("resultPothole").textContent = "0";
    $("resultPuddle").textContent = "0";
    $("resultTime").textContent = "0 ms";

    $("detectionDetails").innerHTML =
        '<p class="muted">Belum ada hasil deteksi.</p>';
}

function resetImage() {
    selectedFile = null;
    latestResult = null;

    imageInput.value = "";
    $("inputPreview").src = "";

    $("uploadPlaceholder").classList.remove("hidden");
    $("previewWrapper").classList.add("hidden");

    $("detectBtn").disabled = true;
    $("downloadBtn").disabled = true;

    resetDetectionResult();
}

$("removeImage").addEventListener("click", resetImage);
$("resetBtn").addEventListener("click", resetImage);

// =====================================================
// CONNECT TO FLASK API
// =====================================================

async function detectImage(file) {
    const formData = new FormData();

    formData.append("image", file, file.name || "camera.jpg");

    const response = await fetch("/api/detect", {
        method: "POST",
        body: formData
    });

    let data;

    try {
        data = await response.json();
    } catch {
        throw new Error("Respons server tidak valid.");
    }

    if (!response.ok || !data.success) {
        throw new Error(data.message || "Detection gagal.");
    }

    return data;
}

// =====================================================
// IMAGE DETECTION
// =====================================================

$("detectBtn").addEventListener("click", async () => {
    if (!selectedFile) return;

    $("detectBtn").disabled = true;

    $("detectBtn").innerHTML = `
        <i class="fa-solid fa-spinner fa-spin"></i>
        Processing...
    `;

    $("resultStatus").textContent = "Processing";

    try {
        const data = await detectImage(selectedFile);

        displayDetection(data);

        saveDetectionRecord(data, selectedFile.name);

        showToast("Deteksi gambar berhasil.");

    } catch (error) {
        console.error(error);
        showToast(error.message, true);
        $("resultStatus").textContent = "Failed";
    } finally {
        $("detectBtn").disabled = false;

        $("detectBtn").innerHTML = `
            <i class="fa-solid fa-wand-magic-sparkles"></i>
            Start Detection
        `;
    }
});

function displayDetection(data) {
    latestResult = data;

    $("resultPreview").innerHTML = `
        <img
            src="${escapeHTML(data.result_image)}?t=${Date.now()}"
            alt="Detection Result">
    `;

    $("resultStatus").textContent = "Completed";

    $("resultTotal").textContent = data.total_objects;
    $("resultPothole").textContent = data.counts.pothole;
    $("resultPuddle").textContent = data.counts.puddle;
    $("resultTime").textContent = data.inference_ms + " ms";

    $("downloadBtn").disabled = false;

    if (!data.detections.length) {
        $("detectionDetails").innerHTML = `
            <p class="muted">Tidak ada objek terdeteksi.</p>
        `;
        return;
    }

    $("detectionDetails").innerHTML =
        data.detections.map(item => {
            const label = item.class === "puddle"
                ? "Genangan Air"
                : "Pothole";

            return `
                <div class="detection-row">
                    <span class="detection-class">${label}</span>
                    <span class="confidence-label">
                        ${Number(item.confidence_percent).toFixed(2)}%
                    </span>
                </div>
            `;
        }).join("");
}

$("downloadBtn").addEventListener("click", () => {
    if (!latestResult?.result_image) return;

    const link = document.createElement("a");

    link.href = latestResult.result_image;
    link.download = "roadvision-result.jpg";

    document.body.appendChild(link);
    link.click();
    link.remove();
});

// =====================================================
// HISTORY
// =====================================================

function saveDetectionRecord(data, filename) {
    const history = getHistory();

    history.unshift({
        id: Date.now() + Math.random(),
        filename: filename || "image.jpg",
        date: new Date().toISOString(),
        image: data.original_image,
        result: data.result_image,
        total: data.total_objects,
        pothole: data.counts.pothole,
        puddle: data.counts.puddle,
        inference: data.inference_ms,
        detections: data.detections
    });

    saveHistory(history);

    updateDashboard();
}

function renderHistory() {
    const history = getHistory();

    const search = $("historySearch").value.toLowerCase();

    const filtered = history.filter(item =>
        item.filename.toLowerCase().includes(search)
    );

    const totalPotholes = history.reduce(
        (sum, item) => sum + item.pothole, 0
    );

    const totalPuddles = history.reduce(
        (sum, item) => sum + item.puddle, 0
    );

    const average = history.length
        ? history.reduce(
            (sum, item) => sum + item.inference, 0
        ) / history.length
        : 0;

    $("historyRecords").textContent = history.length;
    $("historyPotholes").textContent = totalPotholes;
    $("historyPuddles").textContent = totalPuddles;
    $("historyAverage").textContent = average.toFixed(1) + " ms";

    if (!filtered.length) {
        $("historyBody").innerHTML = `
            <tr>
                <td colspan="7" class="table-empty">
                    Belum ada riwayat deteksi.
                </td>
            </tr>
        `;
        return;
    }

    $("historyBody").innerHTML = filtered.map(item => `
        <tr>
            <td>
                <img src="${escapeHTML(item.image)}" alt="Image">
            </td>
            <td>
                <strong>${escapeHTML(item.filename)}</strong>
                <br>
                <small>${formatDate(item.date)}</small>
            </td>
            <td>
                <span class="count-pill">${item.total} Objects</span>
            </td>
            <td class="orange-text">${item.pothole}</td>
            <td class="blue-text">${item.puddle}</td>
            <td>${Number(item.inference).toFixed(2)} ms</td>
            <td>
                <button class="table-action" data-id="${item.id}">
                    <i class="fa-solid fa-eye"></i>
                </button>
            </td>
        </tr>
    `).join("");

    document.querySelectorAll(".table-action").forEach(button => {
        button.addEventListener("click", () => {
            const item = getHistory().find(
                record => String(record.id) === button.dataset.id
            );

            if (!item) return;

            navigate("image");

            $("resultPreview").innerHTML = `
                <img src="${escapeHTML(item.result)}?t=${Date.now()}"
                     alt="Historical detection">
            `;

            $("resultStatus").textContent = "History";

            $("resultTotal").textContent = item.total;
            $("resultPothole").textContent = item.pothole;
            $("resultPuddle").textContent = item.puddle;
            $("resultTime").textContent = item.inference + " ms";

            latestResult = {
                result_image: item.result
            };

            $("downloadBtn").disabled = false;

            $("detectionDetails").innerHTML =
                (item.detections || []).map(det => `
                    <div class="detection-row">
                        <span class="detection-class">
                            ${det.class === "puddle" ? "Genangan Air" : "Pothole"}
                        </span>
                        <span class="confidence-label">
                            ${(Number(det.confidence) * 100).toFixed(2)}%
                        </span>
                    </div>
                `).join("") || '<p class="muted">Tidak ada detail.</p>';
        });
    });
}

$("historySearch").addEventListener("input", renderHistory);

$("clearHistory").addEventListener("click", () => {
    if (!confirm("Hapus seluruh riwayat deteksi?")) return;

    saveHistory([]);

    renderHistory();
    updateDashboard();
    updateAnalytics();

    showToast("Riwayat berhasil dihapus.");
});

// =====================================================
// EXPORT CSV
// =====================================================

$("exportHistory").addEventListener("click", () => {
    const history = getHistory();

    if (!history.length) {
        showToast("Belum ada data untuk diekspor.", true);
        return;
    }

    const rows = [
        ["Filename", "Date", "Total", "Pothole", "Puddle", "Inference"],
        ...history.map(item => [
            item.filename,
            item.date,
            item.total,
            item.pothole,
            item.puddle,
            item.inference
        ])
    ];

    const csv = rows.map(row =>
        row.map(value =>
            `"${String(value).replace(/"/g, '""')}"`
        ).join(",")
    ).join("\n");

    const blob = new Blob(
        ["\uFEFF" + csv],
        { type: "text/csv;charset=utf-8;" }
    );

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "roadvision-history.csv";

    link.click();

    URL.revokeObjectURL(url);
});

// =====================================================
// DASHBOARD STATISTICS
// =====================================================

function getStats() {
    const history = getHistory();

    return {
        total: history.reduce((sum, item) => sum + item.total, 0),
        pothole: history.reduce((sum, item) => sum + item.pothole, 0),
        puddle: history.reduce((sum, item) => sum + item.puddle, 0),

        average: history.length
            ? history.reduce(
                (sum, item) => sum + item.inference, 0
            ) / history.length
            : 0
    };
}

function updateDashboard() {
    const stats = getStats();
    const history = getHistory();

    $("totalStat").textContent = stats.total.toLocaleString("id-ID");
    $("potholeStat").textContent = stats.pothole.toLocaleString("id-ID");
    $("puddleStat").textContent = stats.puddle.toLocaleString("id-ID");

    $("inferenceStat").textContent =
        stats.average.toFixed(1) + " ms";

    if (!history.length) {
        $("recentList").innerHTML = `
            <div class="empty-state">
                Belum ada riwayat deteksi.
            </div>
        `;
    } else {
        $("recentList").innerHTML = history.slice(0, 5).map(item => `
            <div class="recent-item">
                <img class="recent-thumb"
                     src="${escapeHTML(item.image)}" alt="">
                <div class="recent-info">
                    <strong>${escapeHTML(item.filename)}</strong>
                    <span>${formatDate(item.date)}</span>
                </div>
                <span class="recent-count">
                    ${item.total} Objects
                </span>
            </div>
        `).join("");
    }

    renderActivityChart(history);
}

// =====================================================
// CHART CONFIGURATION - PCR COLORS
// =====================================================

function chartOptions() {
    return {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                position: "bottom",
                labels: {
                    usePointStyle: true,
                    boxWidth: 7,
                    padding: 18,
                    color: "#71838A",
                    font: {
                        size: 10,
                        family: "Inter"
                    }
                }
            }
        },
        scales: {
            x: {
                grid: { display: false },
                ticks: {
                    color: "#84949A",
                    font: { size: 9 }
                }
            },
            y: {
                beginAtZero: true,
                grid: { color: "#EAF0F1" },
                ticks: {
                    precision: 0,
                    color: "#84949A",
                    font: { size: 9 }
                }
            }
        }
    };
}

function renderActivityChart(history) {
    const grouped = {};

    history.slice().reverse().forEach(item => {
        const key = new Date(item.date).toLocaleDateString("id-ID", {
            day: "2-digit",
            month: "short"
        });

        if (!grouped[key]) {
            grouped[key] = {
                pothole: 0,
                puddle: 0
            };
        }

        grouped[key].pothole += item.pothole;
        grouped[key].puddle += item.puddle;
    });

    const labels = Object.keys(grouped).slice(-7);

    if (activityChart) activityChart.destroy();

    activityChart = new Chart($("activityChart"), {
        type: "line",
        data: {
            labels: labels.length ? labels : ["No data"],
            datasets: [
                {
                    label: "Pothole",
                    data: labels.map(key => grouped[key].pothole),
                    borderColor: "#EF152A",
                    backgroundColor: "rgba(239,21,42,.08)",
                    fill: true,
                    tension: .4
                },
                {
                    label: "Water Puddle",
                    data: labels.map(key => grouped[key].puddle),
                    borderColor: "#004B5F",
                    backgroundColor: "rgba(0,75,95,.08)",
                    fill: true,
                    tension: .4
                }
            ]
        },
        options: chartOptions()
    });
}

// =====================================================
// ANALYTICS
// =====================================================

function updateAnalytics() {
    const history = getHistory();
    const stats = getStats();

    const total = stats.pothole + stats.puddle;

    $("analyticsTotal").textContent = total;

    $("analyticsPothole").textContent =
        (total ? stats.pothole / total * 100 : 0).toFixed(1) + "%";

    $("analyticsPuddle").textContent =
        (total ? stats.puddle / total * 100 : 0).toFixed(1) + "%";

    if (trendChart) trendChart.destroy();
    if (distributionChart) distributionChart.destroy();
    if (categoryChart) categoryChart.destroy();

    const recent = history.slice(0, 7).reverse();

    const labels = recent.map(item =>
        new Date(item.date).toLocaleDateString("id-ID", {
            day: "2-digit",
            month: "short"
        })
    );

    trendChart = new Chart($("trendChart"), {
        type: "line",
        data: {
            labels: labels.length ? labels : ["No data"],
            datasets: [
                {
                    label: "Pothole",
                    data: recent.map(item => item.pothole),
                    borderColor: "#EF152A",
                    backgroundColor: "rgba(239,21,42,.08)",
                    fill: true,
                    tension: .4
                },
                {
                    label: "Water Puddle",
                    data: recent.map(item => item.puddle),
                    borderColor: "#004B5F",
                    backgroundColor: "rgba(0,75,95,.08)",
                    fill: true,
                    tension: .4
                }
            ]
        },
        options: chartOptions()
    });

    distributionChart = new Chart($("distributionChart"), {
        type: "doughnut",
        data: {
            labels: ["Pothole", "Water Puddle"],
            datasets: [{
                data: [stats.pothole, stats.puddle],
                backgroundColor: ["#EF152A", "#004B5F"],
                borderWidth: 0,
                hoverOffset: 5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "72%",
            plugins: {
                legend: {
                    position: "bottom",
                    labels: {
                        usePointStyle: true,
                        padding: 20
                    }
                }
            }
        }
    });

    categoryChart = new Chart($("categoryChart"), {
        type: "bar",
        data: {
            labels: ["Pothole", "Water Puddle"],
            datasets: [{
                label: "Detected Objects",
                data: [stats.pothole, stats.puddle],
                backgroundColor: ["#EF152A", "#004B5F"],
                borderRadius: 6,
                maxBarThickness: 65
            }]
        },
        options: chartOptions()
    });
}

// =====================================================
// REAL-TIME CAMERA
// AUTOMATIC DETECTION WITHOUT CAPTURE
// =====================================================

async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
        showToast("Kamera memerlukan HTTPS atau localhost.", true);
        return;
    }

    if (cameraStream) return;

    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "environment",
                width: { ideal: 640 },
                height: { ideal: 480 },
                frameRate: { ideal: 30 }
            },
            audio: false
        });

        const video = $("cameraVideo");

        video.srcObject = cameraStream;

        await video.play();

        $("cameraPlaceholder").classList.add("hidden");
        video.classList.remove("hidden");
        $("cameraOverlay").classList.remove("hidden");

        $("startCamera").disabled = true;
        $("stopCamera").disabled = false;

        $("cameraStatus").textContent = "LIVE DETECTING";
        $("cameraStatus").classList.remove("offline");

        cameraStartedAt = Date.now();
        cameraBusy = false;
        cameraLoopActive = true;

        showToast("Live AI detection dimulai.");

        // Mulai deteksi segera setelah kamera siap.
        clearTimeout(cameraTimer);
        processCameraLoop();

    } catch (error) {
        console.error("Camera error:", error);

        stopCamera();

        showToast(
            "Tidak dapat mengakses kamera. Periksa izin browser.",
            true
        );
    }
}

function stopCamera() {
    cameraLoopActive = false;

    clearTimeout(cameraTimer);
    cameraTimer = null;

    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    cameraStartedAt = null;
    cameraBusy = false;

    const video = $("cameraVideo");

    video.pause();
    video.srcObject = null;
    video.classList.add("hidden");

    $("cameraOverlay").classList.add("hidden");
    $("cameraPlaceholder").classList.remove("hidden");

    $("startCamera").disabled = false;
    $("stopCamera").disabled = true;

    $("cameraStatus").textContent = "OFFLINE";
    $("cameraStatus").classList.add("offline");

    $("cameraPothole").textContent = "0";
    $("cameraPuddle").textContent = "0";
    $("cameraTotal").textContent = "0";
    $("cameraTime").textContent = "0 ms";

    const canvas = $("cameraOverlay");
    const context = canvas.getContext("2d");

    context.clearRect(0, 0, canvas.width, canvas.height);
}

$("startCamera").addEventListener("click", startCamera);
$("stopCamera").addEventListener("click", stopCamera);

// =====================================================
// CAPTURE VIDEO FRAME FOR ONNX
// =====================================================

function captureFrame() {
    const video = $("cameraVideo");
    const canvas = $("cameraCanvas");

    if (!cameraStream || !video.videoWidth) {
        throw new Error("Kamera belum siap.");
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d", {
        alpha: false
    });

    context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    return new Promise((resolve, reject) => {
        canvas.toBlob(blob => {
            if (!blob) {
                reject(new Error("Gagal mengambil frame kamera."));
                return;
            }

            resolve(new File(
                [blob],
                "live_camera.jpg",
                { type: "image/jpeg" }
            ));
        }, "image/jpeg", 0.80);
    });
}

// =====================================================
// DRAW LIVE BOUNDING BOX ON VIDEO
// =====================================================

function drawLiveDetections(data) {
    const video = $("cameraVideo");
    const canvas = $("cameraOverlay");

    if (!video.videoWidth || !video.videoHeight) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    context.clearRect(0, 0, canvas.width, canvas.height);

    (data.detections || []).forEach(detection => {
        const box = detection.bbox;

        if (!box || box.length !== 4) return;

        const [x1, y1, x2, y2] = box;

        const isPuddle = detection.class === "puddle";

        const color = isPuddle ? "#004B5F" : "#EF152A";

        const label = isPuddle
            ? "GENANGAN AIR"
            : "POTHOLE";

        const confidence = Number(detection.confidence) * 100;

        const width = x2 - x1;
        const height = y2 - y1;

        if (width <= 0 || height <= 0) return;

        context.strokeStyle = color;
        context.lineWidth = Math.max(2, canvas.width / 320);
        context.strokeRect(x1, y1, width, height);

        const fontSize = Math.max(13, canvas.width / 55);

        context.font = `bold ${fontSize}px Arial`;

        const text = `${label} ${confidence.toFixed(1)}%`;
        const textWidth = context.measureText(text).width;
        const labelHeight = fontSize + 12;

        const labelY = Math.max(0, y1 - labelHeight);

        context.fillStyle = color;

        context.fillRect(
            x1,
            labelY,
            textWidth + 14,
            labelHeight
        );

        context.fillStyle = "#FFFFFF";

        context.fillText(
            text,
            x1 + 7,
            labelY + fontSize + 3
        );
    });
}

// =====================================================
// CONTINUOUS AUTOMATIC FRAME LOOP
// =====================================================

async function processCameraLoop() {
    if (!cameraLoopActive || !cameraStream) return;

    await processCameraFrame();

    // Frame berikutnya diproses setelah frame sebelumnya selesai.
    // Tidak ada request yang berjalan bersamaan.
    if (cameraLoopActive && cameraStream) {
        cameraTimer = setTimeout(() => {
            processCameraLoop();
        }, 100);
    }
}

// =====================================================
// PROCESS CAMERA FRAME
// =====================================================

async function processCameraFrame() {
    if (cameraBusy || !cameraStream) return;

    cameraBusy = true;

    try {
        const file = await captureFrame();

        if (!cameraStream || !cameraLoopActive) return;

        const data = await detectImage(file);

        if (!cameraStream || !cameraLoopActive) return;

        $("cameraPothole").textContent =
            data.counts.pothole;

        $("cameraPuddle").textContent =
            data.counts.puddle;

        $("cameraTotal").textContent =
            data.total_objects;

        $("cameraTime").textContent =
            data.inference_ms + " ms";

        drawLiveDetections(data);

    } catch (error) {
        console.error("Live detection error:", error);

    } finally {
        cameraBusy = false;
    }
}

// =====================================================
// CAMERA TIMER
// =====================================================

setInterval(() => {
    if (!cameraStartedAt || !cameraStream) return;

    const elapsed = Math.floor(
        (Date.now() - cameraStartedAt) / 1000
    );

    const hours = String(
        Math.floor(elapsed / 3600)
    ).padStart(2, "0");

    const minutes = String(
        Math.floor((elapsed % 3600) / 60)
    ).padStart(2, "0");

    const seconds = String(
        elapsed % 60
    ).padStart(2, "0");

    $("cameraClock").textContent =
        `${hours}:${minutes}:${seconds}`;

}, 1000);

// =====================================================
// CLEANUP
// =====================================================

window.addEventListener("beforeunload", () => {
    cameraLoopActive = false;

    clearTimeout(cameraTimer);

    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
    }
});

// =====================================================
// INITIALIZE
// =====================================================

updateDashboard();
renderHistory();
updateAnalytics();

console.log("RoadVision AI PCR initialized.");
