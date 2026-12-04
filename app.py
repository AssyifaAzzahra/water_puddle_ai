import os
import uuid
import time
import json
import threading
import cv2
import numpy as np
import onnxruntime as ort

from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, request, jsonify

# =====================================================
# KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best.onnx"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"
CAPTURE_FOLDER = BASE_DIR / "static" / "captures"
DATA_FOLDER = BASE_DIR / "data"
HISTORY_FILE = DATA_FOLDER / "realtime_history.json"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
CLASS_NAMES = ["pothole", "puddle"]

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMAGE_SIZE = 640
DEVICE = "CPU"

# Simpan capture maksimal sekali setiap 5 detik
SAVE_INTERVAL = 5
MAX_HISTORY = 1000

history_lock = threading.Lock()
last_capture_time = 0

# =====================================================
# INISIALISASI FLASK
# =====================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

for folder in (
    UPLOAD_FOLDER,
    RESULT_FOLDER,
    CAPTURE_FOLDER,
    DATA_FOLDER
):
    folder.mkdir(parents=True, exist_ok=True)

# =====================================================
# LOAD MODEL ONNX
# =====================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model ONNX tidak ditemukan: {MODEL_PATH}"
    )

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

print("====================================")
print("YOLO11n ONNX BERHASIL DIMUAT")
print("Model:", MODEL_PATH)
print("Input:", input_name)
print("Provider:", session.get_providers())
print("====================================")


# =====================================================
# HISTORI REAL-TIME
# =====================================================

def read_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, list) else []

    except (OSError, json.JSONDecodeError):
        app.logger.exception("Gagal membaca file histori")
        return []


def write_history(records):
    temporary_file = HISTORY_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2
        )

    os.replace(temporary_file, HISTORY_FILE)


def count_detections(detections):
    counts = {
        "pothole": 0,
        "puddle": 0
    }

    for item in detections:
        if item["class"] in counts:
            counts[item["class"]] += 1

    return counts


def save_realtime_capture(
    annotated_image,
    detections,
    inference_ms
):
    global last_capture_time

    now = time.time()

    with history_lock:

        if now - last_capture_time < SAVE_INTERVAL:
            return None

        filename = f"realtime_{uuid.uuid4().hex}.jpg"
        destination = CAPTURE_FOLDER / filename

        saved = cv2.imwrite(
            str(destination),
            annotated_image,
            [cv2.IMWRITE_JPEG_QUALITY, 92]
        )

        if not saved:
            return None

        counts = count_detections(detections)

        record = {
            "id": uuid.uuid4().hex,
            "filename": filename,
            "image": f"/static/captures/{filename}",
            "date": datetime.now().astimezone().isoformat(),
            "total": len(detections),
            "pothole": counts["pothole"],
            "puddle": counts["puddle"],
            "inference": round(inference_ms, 2),
            "detections": [
                {
                    "class": item["class"],
                    "confidence": round(
                        item["confidence"], 4
                    ),
                    "confidence_percent": round(
                        item["confidence"] * 100, 2
                    ),
                    "bbox": item["bbox"]
                }
                for item in detections
            ]
        }

        records = read_history()
        records.insert(0, record)

        # Maksimal 1000 data histori
        for old_record in records[MAX_HISTORY:]:

            old_filename = old_record.get("filename", "")

            if (
                old_filename
                and Path(old_filename).name == old_filename
            ):
                old_path = CAPTURE_FOLDER / old_filename

                if old_path.exists():
                    old_path.unlink()

        records = records[:MAX_HISTORY]

        write_history(records)

        last_capture_time = now

        return record


# =====================================================
# HELPER
# =====================================================

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def letterbox(image, new_shape=640):

    height, width = image.shape[:2]

    ratio = min(
        new_shape / height,
        new_shape / width
    )

    new_width = int(round(width * ratio))
    new_height = int(round(height * ratio))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )

    dw = (new_shape - new_width) / 2
    dh = (new_shape - new_height) / 2

    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    return padded, ratio, left, top


# =====================================================
# PREPROCESSING
# =====================================================

def preprocess_image(image):

    padded, ratio, pad_x, pad_y = letterbox(
        image,
        IMAGE_SIZE
    )

    image_rgb = cv2.cvtColor(
        padded,
        cv2.COLOR_BGR2RGB
    )

    image_rgb = image_rgb.astype(np.float32) / 255.0

    image_chw = np.transpose(
        image_rgb,
        (2, 0, 1)
    )

    input_tensor = np.expand_dims(
        image_chw,
        axis=0
    ).astype(np.float32)

    return input_tensor, ratio, pad_x, pad_y


# =====================================================
# POSTPROCESSING + NMS
# =====================================================

def postprocess(
    output,
    original_shape,
    ratio,
    pad_x,
    pad_y
):

    original_height, original_width = original_shape[:2]

    predictions = np.squeeze(output)

    if predictions.ndim != 2:
        return []

    # Format YOLO11 ONNX:
    # [4 + jumlah kelas, jumlah kandidat]

    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    detections = []

    for prediction in predictions:

        if len(prediction) < 5:
            continue

        box = prediction[:4]
        class_scores = prediction[4:]

        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        if class_id >= len(CLASS_NAMES):
            continue

        x_center, y_center, width, height = box

        x1 = (
            x_center - width / 2 - pad_x
        ) / ratio

        y1 = (
            y_center - height / 2 - pad_y
        ) / ratio

        x2 = (
            x_center + width / 2 - pad_x
        ) / ratio

        y2 = (
            y_center + height / 2 - pad_y
        ) / ratio

        x1 = max(
            0,
            min(original_width - 1, int(round(x1)))
        )

        y1 = max(
            0,
            min(original_height - 1, int(round(y1)))
        )

        x2 = max(
            0,
            min(original_width - 1, int(round(x2)))
        )

        y2 = max(
            0,
            min(original_height - 1, int(round(y2)))
        )

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "class_id": class_id,
            "class": CLASS_NAMES[class_id],
            "confidence": confidence,
            "bbox": [x1, y1, x2, y2]
        })

    final_detections = []

    for class_id in range(len(CLASS_NAMES)):

        class_items = [
            item
            for item in detections
            if item["class_id"] == class_id
        ]

        if not class_items:
            continue

        boxes = [
            [
                item["bbox"][0],
                item["bbox"][1],
                item["bbox"][2] - item["bbox"][0],
                item["bbox"][3] - item["bbox"][1]
            ]
            for item in class_items
        ]

        scores = [
            item["confidence"]
            for item in class_items
        ]

        indexes = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            CONFIDENCE_THRESHOLD,
            IOU_THRESHOLD
        )

        if len(indexes) > 0:

            for index in np.array(indexes).flatten():
                final_detections.append(
                    class_items[int(index)]
                )

    return final_detections


# =====================================================
# DRAW BOUNDING BOX
# =====================================================

def draw_detections(image, detections):

    result = image.copy()

    colors = {
        0: (0, 0, 255),
        1: (0, 180, 160)
    }

    for detection in detections:

        x1, y1, x2, y2 = detection["bbox"]

        class_id = detection["class_id"]
        confidence = detection["confidence"]

        color = colors.get(
            class_id,
            (255, 255, 0)
        )

        if detection["class"] == "puddle":
            name = "Genangan Air"
        else:
            name = "Pothole"

        label = f"{name}: {confidence * 100:.1f}%"

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            result,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return result


# =====================================================
# FORMAT HASIL
# =====================================================

def format_detections(detections):

    return [
        {
            "class": item["class"],
            "confidence": round(
                item["confidence"], 4
            ),
            "confidence_percent": round(
                item["confidence"] * 100, 2
            ),
            "bbox": item["bbox"]
        }
        for item in detections
    ]


# =====================================================
# HALAMAN UTAMA
# =====================================================

@app.route("/")
def index():
    return render_template("index.html")


# =====================================================
# API DETEKSI GAMBAR DAN KAMERA
# =====================================================

@app.route("/api/detect", methods=["POST"])
def detect_image():

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "message": "Gambar belum dipilih."
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "message": "Nama file tidak valid."
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "message": "Format gambar tidak didukung."
        }), 400

    source = request.form.get("source", "upload")

    if source not in ("upload", "live"):
        source = "upload"

    unique_name = f"{uuid.uuid4().hex}.jpg"

    upload_path = UPLOAD_FOLDER / unique_name
    result_path = RESULT_FOLDER / unique_name

    try:

        image_bytes = np.frombuffer(
            file.read(),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:
            return jsonify({
                "success": False,
                "message": "Gambar tidak dapat dibaca."
            }), 400

        input_tensor, ratio, pad_x, pad_y = preprocess_image(
            image
        )

        start_time = time.perf_counter()

        outputs = session.run(
            None,
            {input_name: input_tensor}
        )

        inference_ms = (
            time.perf_counter() - start_time
        ) * 1000

        detections = postprocess(
            outputs[0],
            image.shape,
            ratio,
            pad_x,
            pad_y
        )

        annotated = draw_detections(
            image,
            detections
        )

        counts = count_detections(detections)

        saved_record = None

        if source == "live":

            # Simpan otomatis jika ada objek
            if detections:

                saved_record = save_realtime_capture(
                    annotated,
                    detections,
                    inference_ms
                )

        else:

            # Penyimpanan gambar upload
            cv2.imwrite(
                str(upload_path),
                image
            )

            cv2.imwrite(
                str(result_path),
                annotated
            )

        return jsonify({
            "success": True,
            "message": "Deteksi berhasil.",
            "source": source,

            "original_image": (
                f"/static/uploads/{unique_name}"
                if source == "upload"
                else None
            ),

            "result_image": (
                f"/static/results/{unique_name}"
                if source == "upload"
                else None
            ),

            "total_objects": len(detections),
            "counts": counts,
            "detections": format_detections(detections),
            "inference_ms": round(inference_ms, 2),
            "device": DEVICE,

            "saved": saved_record is not None,
            "saved_record": saved_record
        })

    except Exception as error:

        app.logger.exception(
            "Kesalahan saat deteksi"
        )

        return jsonify({
            "success": False,
            "message": f"Terjadi kesalahan: {error}"
        }), 500


# =====================================================
# API AMBIL HISTORI REAL-TIME
# =====================================================

@app.route("/api/realtime/history", methods=["GET"])
def get_realtime_history():

    with history_lock:
        records = read_history()

    return jsonify({
        "success": True,
        "total": len(records),
        "history": records
    })


# =====================================================
# API HAPUS SATU HISTORI
# =====================================================

@app.route(
    "/api/realtime/history/<record_id>",
    methods=["DELETE"]
)
def delete_realtime_history(record_id):

    with history_lock:

        records = read_history()

        record = next(
            (
                item
                for item in records
                if item.get("id") == record_id
            ),
            None
        )

        if record is None:
            return jsonify({
                "success": False,
                "message": "Data tidak ditemukan."
            }), 404

        records = [
            item
            for item in records
            if item.get("id") != record_id
        ]

        write_history(records)

        filename = record.get("filename", "")

        if (
            filename
            and Path(filename).name == filename
        ):

            path = CAPTURE_FOLDER / filename

            if path.exists():
                path.unlink()

    return jsonify({
        "success": True,
        "message": "Histori berhasil dihapus."
    })


# =====================================================
# API HAPUS SEMUA HISTORI
# =====================================================

@app.route(
    "/api/realtime/history",
    methods=["DELETE"]
)
def clear_realtime_history():

    with history_lock:

        records = read_history()

        for record in records:

            filename = record.get("filename", "")

            if (
                filename
                and Path(filename).name == filename
            ):

                path = CAPTURE_FOLDER / filename

                if path.exists():
                    path.unlink()

        write_history([])

    return jsonify({
        "success": True,
        "message": "Seluruh histori real-time berhasil dihapus."
    })


# =====================================================
# ERROR HANDLER
# =====================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "message": "Ukuran gambar maksimal 10 MB."
    }), 413


# =====================================================
# RUN SERVER
# =====================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
