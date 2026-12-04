// =====================================================
// ROADVISION AI - PCR EDITION
// Flask + YOLO11n ONNX + OpenCV
// =====================================================

const $ = (id) => document.getElementById(id);
const STORAGE_KEY = "roadvision_pcr_history";

let selectedFile = null;
let latestResult = null;

let cameraStream = null;
let cameraBusy = false;
let cameraLoopActive = false;
let cameraStartedAt = null;
let cameraClockTimer = null;

let activityChart = null;
let trendChart = null;
let distributionChart = null;
let categoryChart = null;

let uploadHistory = [];


// =====================================================
// UTILITIES
// =====================================================

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    }[char]));
}


function formatDate(value) {
    const date = new Date(value);

    if (Number.isNaN(date.getTime())) {
        return String(value || "-");
    }

    return date.toLocaleString("id-ID", {
        day: "2-digit",
        month: "short",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit"
    });
}


function showToast(message, isError = false) {
    const toast = $("toast");

    if (!toast) return;

    const messageElement = $("toastMessage");

    if (messageElement) {
        messageElement.textContent = message;
    }

    toast.classList.toggle("error", isError);
    toast.classList.add("show");

    window.clearTimeout(showToast.timer);

    showToast.timer = window.setTimeout(() => {
        toast.classList.remove("show");
    }, 3000);
}


function safeNumber(value) {
    return Number(value || 0);
}


// =====================================================
// NAVIGATION
// =====================================================

function navigate(page) {

    document.querySelectorAll(".page").forEach((section) => {
        section.classList.toggle(
            "active",
            section.id === `page-${page}`
        );
    });

    document.querySelectorAll(".nav-item").forEach((item) => {
        item.classList.toggle(
            "active",
            item.dataset.page === page
        );
    });

    const names = {
        dashboard: "Dashboard",
        image: "Image Detection",
        camera: "Real-time Camera",
        history: "Detection History",
        analytics: "Analytics",
        settings: "Settings"
    };

    if ($("breadcrumb")) {
        $("breadcrumb").textContent = names[page] || page;
    }

    $("sidebar")?.classList.remove("open");

    if (page === "history") {
        renderHistory();
        loadRealtimeHistory();
    }

    if (page === "dashboard") {
        updateDashboard();
        loadRealtimeHistory();
    }

    if (page === "camera") {
        loadRealtimeHistory();
    }

    if (page === "analytics") {
        updateAnalytics();
    }
}

window.navigate = navigate;


document.querySelectorAll(".nav-item").forEach((item) => {
    item.addEventListener("click", () => {
        navigate(item.dataset.page);
    });
});


$("menuToggle")?.addEventListener("click", () => {
    $("sidebar")?.classList.toggle("open");
});


$("closeSidebar")?.addEventListener("click", () => {
    $("sidebar")?.classList.remove("open");
});


// =====================================================
// DATE
// =====================================================

if ($("currentDate")) {

    $("currentDate").textContent = new Date().toLocaleDateString(
        "id-ID",
        {
            weekday: "long",
            day: "numeric",
            month: "long",
            year: "numeric"
        }
    );

}


// =====================================================
// IMAGE UPLOAD
// =====================================================

$("browseBtn")?.addEventListener("click", () => {
    $("imageInput")?.click();
});


$("imageInput")?.addEventListener("change", (event) => {

    const file = event.target.files?.[0];

    if (file) {
        selectImage(file);
    }

});


function selectImage(file) {

    if (!file.type.startsWith("image/")) {
        showToast("Pilih file gambar yang valid.", true);
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        showToast("Ukuran gambar maksimal 10 MB.", true);
        return;
    }

    selectedFile = file;

    const reader = new FileReader();

    reader.onload = (event) => {

        if ($("inputPreview")) {
            $("inputPreview").src = event.target.result;
        }

        $("uploadPlaceholder")?.classList.add("hidden");
        $("previewWrapper")?.classList.remove("hidden");

        $("fileName").textContent = file.name;
        $("detectBtn").disabled = false;

    };

    reader.readAsDataURL(file);
}


// Drag and drop

$("dropZone")?.addEventListener("dragover", (event) => {

    event.preventDefault();

    $("dropZone").classList.add("dragover");

});


$("dropZone")?.addEventListener("dragleave", () => {

    $("dropZone")?.classList.remove("dragover");

});


$("dropZone")?.addEventListener("drop", (event) => {

    event.preventDefault();

    $("dropZone")?.classList.remove("dragover");

    const file = event.dataTransfer.files?.[0];

    if (file) {
        selectImage(file);
    }

});


// =====================================================
// RESET IMAGE
// =====================================================

function resetImage() {

    selectedFile = null;
    latestResult = null;

    if ($("imageInput")) {
        $("imageInput").value = "";
    }

    $("uploadPlaceholder")?.classList.remove("hidden");
    $("previewWrapper")?.classList.add("hidden");

    $("detectBtn").disabled = true;

    if ($("resultPreview")) {

        $("resultPreview").innerHTML = `
            <div class="empty-result">
                <i class="fa-solid fa-microscope"></i>
                <h3>Detection Result</h3>
                <p>Hasil gambar akan muncul di sini.</p>
            </div>
        `;

    }

    $("resultStatus").textContent = "Waiting";
    $("resultTotal").textContent = "0";
    $("resultPothole").textContent = "0";
    $("resultPuddle").textContent = "0";
    $("resultTime").textContent = "0 ms";

    $("detectionDetails").innerHTML = `
        <p class="muted">Belum ada hasil deteksi.</p>
    `;

    $("downloadBtn").disabled = true;

}


$("removeImage")?.addEventListener("click", resetImage);
$("resetBtn")?.addEventListener("click", resetImage);


// =====================================================
// API DETECTION
// =====================================================

async function detectImage(file, source = "upload") {

    const formData = new FormData();

    formData.append(
        "image",
        file,
        file.name || "camera.jpg"
    );

    formData.append("source", source);

    const response = await fetch("/api/detect", {
        method: "POST",
        body: formData
    });

    const data = await response.json();

    if (!response.ok || !data.success) {
        throw new Error(data.message || "Deteksi gagal.");
    }

    return data;

}


// =====================================================
// IMAGE DETECTION BUTTON
// =====================================================

$("detectBtn")?.addEventListener("click", async () => {

    if (!selectedFile) return;

    const button = $("detectBtn");

    button.disabled = true;

    button.innerHTML = `
        <i class="fa-solid fa-spinner fa-spin"></i>
        Processing...
    `;

    try {

        const data = await detectImage(
            selectedFile,
            "upload"
        );

        latestResult = data;

        displayImageResult(data);

        addUploadHistory(
            data,
            selectedFile.name
        );

        showToast("Deteksi gambar berhasil.");

    } catch (error) {

        showToast(error.message, true);

    } finally {

        button.disabled = false;

        button.innerHTML = `
            <i class="fa-solid fa-wand-magic-sparkles"></i>
            Start Detection
        `;

    }

});


// =====================================================
// DISPLAY IMAGE RESULT
// =====================================================

function displayImageResult(data) {

    $("resultStatus").textContent = "Completed";

    $("resultTotal").textContent = data.total_objects;
    $("resultPothole").textContent = data.counts.pothole;
    $("resultPuddle").textContent = data.counts.puddle;

    $("resultTime").textContent = `${data.inference_ms} ms`;

    $("resultPreview").innerHTML = `
        <img
            src="${escapeHTML(data.result_image)}?t=${Date.now()}"
            alt="Detection result"
            class="detected-result-image"
        >
    `;


    if (!data.detections.length) {

        $("detectionDetails").innerHTML = `
            <p class="muted">Tidak ditemukan objek.</p>
        `;

    } else {

        $("detectionDetails").innerHTML = data.detections.map(
            (item, index) => {

                const label = item.class === "puddle"
                    ? "Genangan Air"
                    : "Pothole";

                return `
                    <div class="detection-detail-item">
                        <span>${index + 1}. ${label}</span>
                        <strong>${item.confidence_percent}%</strong>
                    </div>
                `;

            }
        ).join("");

    }

    $("downloadBtn").disabled = false;

}


// =====================================================
// DOWNLOAD IMAGE RESULT
// =====================================================

$("downloadBtn")?.addEventListener("click", () => {

    if (!latestResult?.result_image) return;

    const link = document.createElement("a");

    link.href = latestResult.result_image;
    link.download = "roadvision_detection.jpg";

    link.click();

});


// =====================================================
// UPLOAD HISTORY - LOCAL STORAGE
// =====================================================

function getUploadHistory() {

    try {

        return JSON.parse(
            localStorage.getItem(STORAGE_KEY) || "[]"
        );

    } catch {

        return [];

    }

}


function saveUploadHistory() {

    localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify(uploadHistory)
    );

}


function addUploadHistory(data, filename) {

    uploadHistory.unshift({

        id: crypto.randomUUID
            ? crypto.randomUUID()
            : String(Date.now()),

        filename: filename,

        date: new Date().toISOString(),

        total: data.total_objects,

        pothole: data.counts.pothole,

        puddle: data.counts.puddle,

        inference: data.inference_ms,

        image: data.result_image

    });

    uploadHistory = uploadHistory.slice(0, 500);

    saveUploadHistory();

    renderHistory();

    updateDashboard();

    updateAnalytics();

}


// =====================================================
// RENDER UPLOAD HISTORY
// =====================================================

function renderHistory() {

    uploadHistory = getUploadHistory();

    const body = $("historyBody");

    if (!body) return;

    const query = (
        $("historySearch")?.value || ""
    ).toLowerCase();

    const filtered = uploadHistory.filter((item) => {

        return String(item.filename || "")
            .toLowerCase()
            .includes(query);

    });


    if (!filtered.length) {

        body.innerHTML = `
            <tr>
                <td colspan="7" class="table-empty">
                    Belum ada data.
                </td>
            </tr>
        `;

    } else {

        body.innerHTML = filtered.map((item) => `

            <tr>

                <td>
                    <img
                        class="history-thumb"
                        src="${escapeHTML(item.image)}"
                        alt="Preview"
                    >
                </td>

                <td>
                    <strong>${escapeHTML(item.filename)}</strong>
                    <br>
                    <small>${formatDate(item.date)}</small>
                </td>

                <td>${item.total}</td>

                <td class="red-text">
                    ${item.pothole}
                </td>

                <td class="teal-text">
                    ${item.puddle}
                </td>

                <td>
                    ${item.inference} ms
                </td>

                <td>
                    <a
                        class="table-action"
                        href="${escapeHTML(item.image)}"
                        target="_blank"
                        rel="noopener"
                    >
                        <i class="fa-solid fa-eye"></i>
                    </a>
                </td>

            </tr>

        `).join("");

    }


    const totals = uploadHistory.reduce(
        (acc, item) => {

            acc.pothole += safeNumber(item.pothole);
            acc.puddle += safeNumber(item.puddle);
            acc.inference += safeNumber(item.inference);

            return acc;

        },
        {
            pothole: 0,
            puddle: 0,
            inference: 0
        }
    );


    $("historyRecords").textContent = uploadHistory.length;

    $("historyPotholes").textContent = totals.pothole;

    $("historyPuddles").textContent = totals.puddle;

    $("historyAverage").textContent = uploadHistory.length
        ? `${(totals.inference / uploadHistory.length).toFixed(1)} ms`
        : "0 ms";


    renderRecentList();

}


$("historySearch")?.addEventListener(
    "input",
    renderHistory
);


// =====================================================
// CLEAR UPLOAD HISTORY
// =====================================================

$("clearHistory")?.addEventListener("click", () => {

    if (!confirm("Hapus seluruh histori upload gambar?")) {
        return;
    }

    uploadHistory = [];

    saveUploadHistory();

    renderHistory();

    updateDashboard();

    updateAnalytics();

    showToast("Histori upload berhasil dihapus.");

});


// =====================================================
// EXPORT UPLOAD HISTORY CSV
// =====================================================

$("exportHistory")?.addEventListener("click", () => {

    const rows = [

        [
            "Filename",
            "Date",
            "Total",
            "Pothole",
            "Genangan",
            "Inference (ms)"
        ],

        ...uploadHistory.map((item) => [

            item.filename,
            item.date,
            item.total,
            item.pothole,
            item.puddle,
            item.inference

        ])

    ];

    downloadCSV(
        rows,
        "roadvision_image_history.csv"
    );

});


function downloadCSV(rows, filename) {

    const csv = rows.map((row) => {

        return row.map((value) => {

            return `"${String(value ?? "").replace(/"/g, '""')}"`;

        }).join(",");

    }).join("\n");


    const blob = new Blob(
        ["\uFEFF" + csv],
        {
            type: "text/csv;charset=utf-8;"
        }
    );


    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;
    link.download = filename;

    link.click();

    URL.revokeObjectURL(url);

}


// =====================================================
// RECENT DETECTION
// =====================================================

function renderRecentList() {

    const container = $("recentList");

    if (!container) return;

    const recent = uploadHistory.slice(0, 5);

    if (!recent.length) {

        container.innerHTML = `
            <div class="empty-state">
                Belum ada riwayat deteksi.
            </div>
        `;

        return;

    }


    container.innerHTML = recent.map((item) => `

        <div class="recent-item">

            <img
                src="${escapeHTML(item.image)}"
                alt="Detection"
            >

            <div>
                <strong>${escapeHTML(item.filename)}</strong>
                <small>${formatDate(item.date)}</small>
            </div>

            <b>${item.total}</b>

        </div>

    `).join("");

}


// =====================================================
// REALTIME HISTORY - SERVER STORAGE
// =====================================================

async function loadRealtimeHistory() {

    try {

        const response = await fetch(
            "/api/realtime/history"
        );

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error("Gagal mengambil histori.");
        }

        renderRealtimeHistory(data.history);

    } catch (error) {

        console.error(
            "Realtime history:",
            error
        );

    }

}


// =====================================================
// RENDER REALTIME HISTORY
// =====================================================

function renderRealtimeHistory(records) {

    // Ada dua tabel histori real-time pada halaman.
    // Keduanya diperbarui sekaligus.

    const bodies = document.querySelectorAll(
        "#realtimeHistoryBody"
    );

    const countElement = $("realtimeHistoryCount");

    if (countElement) {
        countElement.textContent = records.length;
    }


    let html = "";

    if (!records.length) {

        html = `
            <tr>
                <td colspan="6" class="table-empty">
                    Belum ada histori real-time.
                </td>
            </tr>
        `;

    } else {

        html = records.map((item) => `

            <tr>

                <td>
                    <img
                        class="realtime-thumb"
                        src="${escapeHTML(item.image)}"
                        alt="Capture"
                    >
                </td>

                <td>
                    <strong>${escapeHTML(item.filename)}</strong>
                    <br>
                    <small>${formatDate(item.date)}</small>
                </td>

                <td>${item.total}</td>

                <td class="red-text">
                    ${item.pothole}
                </td>

                <td class="teal-text">
                    ${item.puddle}
                </td>

                <td>

                    <button
                        class="table-action"
                        type="button"
                        title="Lihat"
                        onclick="viewRealtimeCapture('${escapeHTML(item.id)}')"
                    >
                        <i class="fa-solid fa-eye"></i>
                    </button>

                    <button
                        class="table-action"
                        type="button"
                        title="Unduh"
                        onclick="downloadRealtimeCapture('${escapeHTML(item.id)}')"
                    >
                        <i class="fa-solid fa-download"></i>
                    </button>

                    <button
                        class="table-action"
                        type="button"
                        title="Hapus"
                        onclick="deleteRealtimeCapture('${escapeHTML(item.id)}')"
                    >
                        <i class="fa-solid fa-trash"></i>
                    </button>

                </td>

            </tr>

        `).join("");

    }


    bodies.forEach((body) => {
        body.innerHTML = html;
    });

}


// =====================================================
// GET ONE REALTIME RECORD
// =====================================================

async function getRealtimeRecord(id) {

    const response = await fetch(
        "/api/realtime/history"
    );

    const data = await response.json();

    if (!response.ok || !data.success) {
        throw new Error("Gagal mengambil data.");
    }

    return data.history.find(
        (record) => record.id === id
    );

}


// =====================================================
// VIEW REALTIME CAPTURE
// =====================================================

async function viewRealtimeCapture(id) {

    try {

        const item = await getRealtimeRecord(id);

        if (!item) {
            throw new Error("Data tidak ditemukan.");
        }


        const popup = window.open("", "_blank");

        if (!popup) {

            showToast(
                "Izinkan pop-up browser untuk melihat gambar.",
                true
            );

            return;

        }


        popup.document.write(`

            <!DOCTYPE html>

            <html>

            <head>

                <title>RoadVision Capture</title>

                <style>

                    body {
                        margin: 0;
                        padding: 25px;
                        background: #101820;
                        color: white;
                        font-family: Arial;
                        text-align: center;
                    }

                    img {
                        max-width: 95%;
                        max-height: 80vh;
                        border-radius: 12px;
                    }

                </style>

            </head>

            <body>

                <h2>RoadVision AI - Real-time Capture</h2>

                <p>${escapeHTML(formatDate(item.date))}</p>

                <img src="${escapeHTML(item.image)}">

                <p>
                    Pothole: ${item.pothole}
                    |
                    Genangan: ${item.puddle}
                </p>

            </body>

            </html>

        `);

        popup.document.close();

    } catch (error) {

        showToast(error.message, true);

    }

}


// =====================================================
// DOWNLOAD REALTIME CAPTURE
// =====================================================

async function downloadRealtimeCapture(id) {

    try {

        const item = await getRealtimeRecord(id);

        if (!item) {
            throw new Error("Data tidak ditemukan.");
        }

        const link = document.createElement("a");

        link.href = item.image;
        link.download = item.filename;

        document.body.appendChild(link);

        link.click();

        link.remove();

    } catch (error) {

        showToast(error.message, true);

    }

}


// =====================================================
// DELETE ONE REALTIME CAPTURE
// =====================================================

async function deleteRealtimeCapture(id) {

    if (!confirm("Hapus capture ini?")) {
        return;
    }

    try {

        const response = await fetch(
            `/api/realtime/history/${encodeURIComponent(id)}`,
            {
                method: "DELETE"
            }
        );

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(
                data.message || "Gagal menghapus."
            );
        }

        showToast("Capture berhasil dihapus.");

        loadRealtimeHistory();

    } catch (error) {

        showToast(error.message, true);

    }

}


// =====================================================
// CLEAR ALL REALTIME HISTORY
// =====================================================

async function clearRealtimeHistory() {

    if (!confirm("Hapus seluruh histori real-time kamera?")) {
        return;
    }

    try {

        const response = await fetch(
            "/api/realtime/history",
            {
                method: "DELETE"
            }
        );

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(
                data.message || "Gagal menghapus."
            );
        }

        showToast("Seluruh histori real-time dihapus.");

        loadRealtimeHistory();

    } catch (error) {

        showToast(error.message, true);

    }

}


$("clearRealtimeHistory")?.addEventListener(
    "click",
    clearRealtimeHistory
);


// =====================================================
// REAL-TIME CAMERA
// =====================================================

async function startCamera() {

    if (cameraStream) return;

    try {

        if (!navigator.mediaDevices?.getUserMedia) {
            throw new Error(
                "Browser tidak mendukung akses kamera atau halaman bukan HTTPS/localhost."
            );
        }

        cameraStream = await navigator.mediaDevices.getUserMedia({

            video: {
                facingMode: "environment"
            },

            audio: false

        });


        const video = $("cameraVideo");

        video.srcObject = cameraStream;

        await video.play();


        $("cameraPlaceholder")?.classList.add("hidden");

        video.classList.remove("hidden");

        $("cameraOverlay")?.classList.remove("hidden");


        $("cameraStatus").textContent = "LIVE";

        $("cameraStatus").classList.remove("offline");


        $("startCamera").disabled = true;

        $("stopCamera").disabled = false;


        cameraStartedAt = Date.now();

        cameraLoopActive = true;

        startCameraClock();

        processCameraFrame();


        showToast("Kamera berhasil dimulai.");

    } catch (error) {

        if (cameraStream) {

            cameraStream.getTracks().forEach((track) => {
                track.stop();
            });

            cameraStream = null;

        }

        showToast(
            "Tidak dapat mengakses kamera: " + error.message,
            true
        );

    }

}


// =====================================================
// STOP CAMERA
// =====================================================

function stopCamera() {

    cameraLoopActive = false;


    if (cameraStream) {

        cameraStream.getTracks().forEach((track) => {
            track.stop();
        });

        cameraStream = null;

    }


    const video = $("cameraVideo");

    if (video) {

        video.pause();

        video.srcObject = null;

        video.classList.add("hidden");

    }


    $("cameraOverlay")?.classList.add("hidden");

    $("cameraPlaceholder")?.classList.remove("hidden");


    $("cameraStatus").textContent = "OFFLINE";

    $("cameraStatus").classList.add("offline");


    $("startCamera").disabled = false;

    $("stopCamera").disabled = true;


    window.clearInterval(cameraClockTimer);


    if ($("cameraClock")) {
        $("cameraClock").textContent = "00:00:00";
    }


    showToast("Kamera dihentikan.");

}


$("startCamera")?.addEventListener(
    "click",
    startCamera
);


$("stopCamera")?.addEventListener(
    "click",
    stopCamera
);


// =====================================================
// CAMERA SESSION CLOCK
// =====================================================

function startCameraClock() {

    window.clearInterval(cameraClockTimer);


    const update = () => {

        if (!cameraStartedAt) return;

        const seconds = Math.floor(
            (Date.now() - cameraStartedAt) / 1000
        );

        const hours = String(
            Math.floor(seconds / 3600)
        ).padStart(2, "0");

        const minutes = String(
            Math.floor((seconds % 3600) / 60)
        ).padStart(2, "0");

        const remainingSeconds = String(
            seconds % 60
        ).padStart(2, "0");


        $("cameraClock").textContent =
            `${hours}:${minutes}:${remainingSeconds}`;

    };


    update();

    cameraClockTimer = window.setInterval(
        update,
        1000
    );

}


// =====================================================
// AUTOMATIC CAMERA DETECTION
// =====================================================

async function processCameraFrame() {

    if (!cameraLoopActive || cameraBusy) {
        return;
    }


    const video = $("cameraVideo");

    const canvas = $("cameraCanvas");


    if (
        !video ||
        !canvas ||
        video.readyState < 2 ||
        !video.videoWidth
    ) {

        window.setTimeout(
            processCameraFrame,
            150
        );

        return;

    }


    cameraBusy = true;


    try {

        // Batasi lebar frame agar inferensi tidak terlalu berat
        const maxWidth = 960;

        const scale = Math.min(
            1,
            maxWidth / video.videoWidth
        );


        canvas.width = Math.round(
            video.videoWidth * scale
        );

        canvas.height = Math.round(
            video.videoHeight * scale
        );


        const context = canvas.getContext("2d");

        context.drawImage(
            video,
            0,
            0,
            canvas.width,
            canvas.height
        );


        const blob = await new Promise((resolve) => {

            canvas.toBlob(
                resolve,
                "image/jpeg",
                0.82
            );

        });


        if (!blob) {
            throw new Error("Gagal mengambil frame kamera.");
        }


        const frameFile = new File(
            [blob],
            "camera-frame.jpg",
            {
                type: "image/jpeg"
            }
        );


        // Kirim frame ke backend dengan source live
        const data = await detectImage(
            frameFile,
            "live"
        );


        updateCameraStats(data);


        drawCameraDetections(
            data.detections,
            canvas.width,
            canvas.height
        );


        // Refresh histori hanya jika server menyimpan capture
        if (data.saved) {

            loadRealtimeHistory();

            showToast("Capture real-time berhasil disimpan.");

        }


    } catch (error) {

        console.error(
            "Camera detection:",
            error
        );

    } finally {

        cameraBusy = false;

        // Frame berikutnya diproses setelah frame ini selesai
        if (cameraLoopActive) {

            window.setTimeout(
                processCameraFrame,
                80
            );

        }

    }

}


// =====================================================
// UPDATE CAMERA STATISTICS
// =====================================================

function updateCameraStats(data) {

    $("cameraTotal").textContent =
        data.total_objects;

    $("cameraPothole").textContent =
        data.counts.pothole;

    $("cameraPuddle").textContent =
        data.counts.puddle;

    $("cameraTime").textContent =
        `${data.inference_ms} ms`;

}


// =====================================================
// DRAW CAMERA BOUNDING BOX
// =====================================================

function drawCameraDetections(
    detections,
    width,
    height
) {

    const video = $("cameraVideo");

    const overlay = $("cameraOverlay");

    if (!video || !overlay) return;


    const rect = video.getBoundingClientRect();

    if (!rect.width || !rect.height) return;


    overlay.width = width;

    overlay.height = height;

    overlay.style.width = `${rect.width}px`;

    overlay.style.height = `${rect.height}px`;


    const ctx = overlay.getContext("2d");

    ctx.clearRect(
        0,
        0,
        width,
        height
    );


    const colors = {

        pothole: "#ff4d5e",

        puddle: "#16c7b7"

    };


    detections.forEach((item) => {

        const [
            x1,
            y1,
            x2,
            y2
        ] = item.bbox;


        const color = colors[item.class] || "#ffffff";


        const label = item.class === "puddle"
            ? "Genangan Air"
            : "Pothole";


        const text =
            `${label} ${(item.confidence * 100).toFixed(1)}%`;


        ctx.strokeStyle = color;

        ctx.lineWidth = Math.max(
            2,
            width / 400
        );

        ctx.strokeRect(
            x1,
            y1,
            x2 - x1,
            y2 - y1
        );


        ctx.font = `${Math.max(13, width / 55)}px Arial`;

        const textWidth = ctx.measureText(text).width;

        const boxHeight = Math.max(
            22,
            width / 35
        );


        ctx.fillStyle = color;

        ctx.fillRect(
            x1,
            Math.max(0, y1 - boxHeight),
            textWidth + 12,
            boxHeight
        );


        ctx.fillStyle = "#ffffff";

        ctx.fillText(
            text,
            x1 + 6,
            Math.max(15, y1 - 6)
        );

    });

}


// =====================================================
// DASHBOARD
// =====================================================

function updateDashboard() {

    uploadHistory = getUploadHistory();


    const total = uploadHistory.reduce(
        (sum, item) => sum + safeNumber(item.total),
        0
    );

    const pothole = uploadHistory.reduce(
        (sum, item) => sum + safeNumber(item.pothole),
        0
    );

    const puddle = uploadHistory.reduce(
        (sum, item) => sum + safeNumber(item.puddle),
        0
    );

    const inference = uploadHistory.reduce(
        (sum, item) => sum + safeNumber(item.inference),
        0
    );


    $("totalStat").textContent = total;

    $("potholeStat").textContent = pothole;

    $("puddleStat").textContent = puddle;


    $("inferenceStat").textContent = uploadHistory.length
        ? `${(inference / uploadHistory.length).toFixed(1)} ms`
        : "0 ms";


    renderRecentList();

    renderActivityChart();

}


// =====================================================
// CHART DEFAULTS
// =====================================================

function chartDefaults() {

    return {

        responsive: true,

        maintainAspectRatio: false,

        plugins: {

            legend: {

                labels: {
                    usePointStyle: true
                }

            }

        }

    };

}


// =====================================================
// ACTIVITY CHART
// =====================================================

function renderActivityChart() {

    const canvas = $("activityChart");

    if (!canvas || typeof Chart === "undefined") {
        return;
    }


    const recent = uploadHistory
        .slice(0, 7)
        .reverse();


    if (activityChart) {
        activityChart.destroy();
    }


    activityChart = new Chart(canvas, {

        type: "bar",

        data: {

            labels: recent.map((item) => {

                return new Date(
                    item.date
                ).toLocaleDateString("id-ID");

            }),

            datasets: [

                {

                    label: "Total Objects",

                    data: recent.map((item) => item.total),

                    backgroundColor: "#16b8aa",

                    borderRadius: 6

                }

            ]

        },

        options: chartDefaults()

    });

}


// =====================================================
// ANALYTICS
// =====================================================

function updateAnalytics() {

    uploadHistory = getUploadHistory();


    const totalPothole = uploadHistory.reduce(
        (sum, item) => sum + safeNumber(item.pothole),
        0
    );

    const totalPuddle = uploadHistory.reduce(
        (sum, item) => sum + safeNumber(item.puddle),
        0
    );


    const total = totalPothole + totalPuddle;


    $("analyticsTotal").textContent = total;


    $("analyticsPothole").textContent =
        `${total ? (totalPothole / total * 100).toFixed(1) : 0}%`;


    $("analyticsPuddle").textContent =
        `${total ? (totalPuddle / total * 100).toFixed(1) : 0}%`;


    if (typeof Chart === "undefined") {
        return;
    }


    const recent = uploadHistory
        .slice(0, 7)
        .reverse();


    const labels = recent.map((item) => {

        return new Date(
            item.date
        ).toLocaleDateString("id-ID");

    });


    const potholes = recent.map(
        (item) => item.pothole
    );

    const puddles = recent.map(
        (item) => item.puddle
    );


    // TREND CHART
    if ($("trendChart")) {

        trendChart?.destroy();

        trendChart = new Chart(
            $("trendChart"),
            {

                type: "line",

                data: {

                    labels,

                    datasets: [

                        {

                            label: "Pothole",

                            data: potholes,

                            borderColor: "#f05262",

                            tension: 0.35

                        },

                        {

                            label: "Genangan",

                            data: puddles,

                            borderColor: "#16b8aa",

                            tension: 0.35

                        }

                    ]

                },

                options: chartDefaults()

            }
        );

    }


    // DISTRIBUTION CHART
    if ($("distributionChart")) {

        distributionChart?.destroy();

        distributionChart = new Chart(
            $("distributionChart"),
            {

                type: "doughnut",

                data: {

                    labels: [
                        "Pothole",
                        "Genangan Air"
                    ],

                    datasets: [

                        {

                            data: [
                                totalPothole,
                                totalPuddle
                            ],

                            backgroundColor: [
                                "#f05262",
                                "#16b8aa"
                            ]

                        }

                    ]

                },

                options: chartDefaults()

            }
        );

    }


    // CATEGORY CHART
    if ($("categoryChart")) {

        categoryChart?.destroy();

        categoryChart = new Chart(
            $("categoryChart"),
            {

                type: "bar",

                data: {

                    labels: [
                        "Pothole",
                        "Genangan Air"
                    ],

                    datasets: [

                        {

                            label: "Jumlah Objek",

                            data: [
                                totalPothole,
                                totalPuddle
                            ],

                            backgroundColor: [
                                "#f05262",
                                "#16b8aa"
                            ],

                            borderRadius: 6

                        }

                    ]

                },

                options: chartDefaults()

            }
        );

    }

}


// =====================================================
// INITIALIZATION
// =====================================================

uploadHistory = getUploadHistory();

renderHistory();

updateDashboard();

updateAnalytics();

loadRealtimeHistory();


// =====================================================
// CLEANUP CAMERA
// =====================================================

window.addEventListener("beforeunload", () => {

    cameraLoopActive = false;

    if (cameraStream) {

        cameraStream.getTracks().forEach((track) => {
            track.stop();
        });

    }

});
