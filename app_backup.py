
import os
import uuid
import time
import cv2
import numpy as np
import onnxruntime as ort

from pathlib import Path
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename


# =====================================================
# KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best.onnx"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

CLASS_NAMES = ["pothole", "puddle"]

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMAGE_SIZE = 640

DEVICE = "CPU"


# =====================================================
# INISIALISASI FLASK
# =====================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)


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
# HELPER
# =====================================================

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def get_class_name(class_id):
    if 0 <= class_id < len(CLASS_NAMES):
        return CLASS_NAMES[class_id]

    return f"class_{class_id}"


def letterbox(image, new_shape=640):
    """
    Resize gambar dengan mempertahankan rasio aspek,
    lalu menambahkan padding agar ukurannya 640x640.
    """

    height, width = image.shape[:2]

    ratio = min(new_shape / height, new_shape / width)

    new_width = int(round(width * ratio))
    new_height = int(round(height * ratio))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )

    dw = new_shape - new_width
    dh = new_shape - new_height

    dw /= 2
    dh /= 2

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

    # BGR ke RGB
    image_rgb = cv2.cvtColor(
        padded,
        cv2.COLOR_BGR2RGB
    )

    # Normalisasi 0-1
    image_rgb = image_rgb.astype(np.float32) / 255.0

    # HWC ke CHW
    image_chw = np.transpose(
        image_rgb,
        (2, 0, 1)
    )

    # Tambahkan batch dimension
    input_tensor = np.expand_dims(
        image_chw,
        axis=0
    ).astype(np.float32)

    return input_tensor, ratio, pad_x, pad_y


# =====================================================
# POSTPROCESSING + NMS
# =====================================================

def postprocess(output, original_shape, ratio, pad_x, pad_y):
    original_height, original_width = original_shape[:2]

    predictions = np.squeeze(output)

    # Format standar YOLO11 ONNX:
    # [4 + jumlah kelas, jumlah kandidat]
    if predictions.ndim != 2:
        return []

    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    detections = []

    for prediction in predictions:

        if len(prediction) < 5:
            continue

        # YOLO11: x_center, y_center, width, height, class scores
        box = prediction[:4]
        class_scores = prediction[4:]

        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        if class_id >= len(CLASS_NAMES):
            continue

        x_center, y_center, width, height = box

        # xywh ke xyxy pada ukuran input model
        x1 = (x_center - width / 2 - pad_x) / ratio
        y1 = (y_center - height / 2 - pad_y) / ratio
        x2 = (x_center + width / 2 - pad_x) / ratio
        y2 = (y_center + height / 2 - pad_y) / ratio

        # Batasi koordinat sesuai ukuran gambar asli
        x1 = max(0, min(original_width - 1, int(round(x1))))
        y1 = max(0, min(original_height - 1, int(round(y1))))
        x2 = max(0, min(original_width - 1, int(round(x2))))
        y2 = max(0, min(original_height - 1, int(round(y2))))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "class_id": class_id,
            "class": get_class_name(class_id),
            "confidence": confidence,
            "bbox": [x1, y1, x2, y2]
        })

    # NMS dilakukan terpisah untuk setiap kelas
    final_detections = []

    for class_id in range(len(CLASS_NAMES)):

        class_detections = [
            item for item in detections
            if item["class_id"] == class_id
        ]

        if not class_detections:
            continue

        boxes = [
            [
                item["bbox"][0],
                item["bbox"][1],
                item["bbox"][2] - item["bbox"][0],
                item["bbox"][3] - item["bbox"][1]
            ]
            for item in class_detections
        ]

        scores = [
            item["confidence"]
            for item in class_detections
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
                    class_detections[int(index)]
                )

    return final_detections


# =====================================================
# GAMBAR BOUNDING BOX
# =====================================================

def draw_detections(image, detections):

    result = image.copy()

    # Warna bounding box
    colors = {
        0: (0, 165, 255),   # Pothole
        1: (0, 255, 0)      # Puddle
    }

    for detection in detections:

        x1, y1, x2, y2 = detection["bbox"]

        class_id = detection["class_id"]
        class_name = detection["class"]
        confidence = detection["confidence"]

        color = colors.get(class_id, (255, 255, 0))

        label = (
            f"{class_name}: {confidence * 100:.1f}%"
        )

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        text_y = max(y1 - 10, 20)

        cv2.putText(
            result,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return result


# =====================================================
# HITUNG DETEKSI
# =====================================================

def count_detections(detections):

    counts = {
        "pothole": 0,
        "puddle": 0
    }

    for detection in detections:
        class_name = detection["class"]

        if class_name in counts:
            counts[class_name] += 1

    return counts


# =====================================================
# HALAMAN UTAMA
# =====================================================

@app.route("/")
def index():
    return render_template("index.html")


# =====================================================
# API DETEKSI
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

    unique_name = f"{uuid.uuid4().hex}.jpg"

    upload_path = UPLOAD_FOLDER / unique_name
    result_path = RESULT_FOLDER / unique_name

    try:
        # Simpan gambar upload
        file.save(upload_path)

        image = cv2.imread(str(upload_path))

        if image is None:
            return jsonify({
                "success": False,
                "message": "Gambar tidak dapat dibaca."
            }), 400

        # Preprocessing
        input_tensor, ratio, pad_x, pad_y = preprocess_image(
            image
        )

        # ONNX inference
        start_time = time.perf_counter()

        outputs = session.run(
            None,
            {input_name: input_tensor}
        )

        inference_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Postprocessing + NMS
        detections = postprocess(
            outputs[0],
            image.shape,
            ratio,
            pad_x,
            pad_y
        )

        # Gambar bounding box
        annotated_image = draw_detections(
            image,
            detections
        )

        cv2.imwrite(
            str(result_path),
            annotated_image
        )

        counts = count_detections(detections)

        # Format hasil agar sesuai dengan frontend
        formatted_detections = []

        for detection in detections:

            confidence = detection["confidence"]

            formatted_detections.append({
                "class": detection["class"],
                "confidence": round(confidence, 4),
                "confidence_percent": round(
                    confidence * 100,
                    2
                ),
                "bbox": detection["bbox"]
            })

        return jsonify({
            "success": True,
            "message": "Deteksi berhasil.",
            "original_image": f"/static/uploads/{unique_name}",
            "result_image": f"/static/results/{unique_name}",
            "total_objects": len(detections),
            "counts": counts,
            "detections": formatted_detections,
            "inference_ms": round(inference_ms, 2),
            "device": DEVICE
        })

    except Exception as error:

        app.logger.exception("Kesalahan saat deteksi")

        return jsonify({
            "success": False,
            "message": f"Terjadi kesalahan saat deteksi: {str(error)}"
        }), 500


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
