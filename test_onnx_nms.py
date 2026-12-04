
import cv2
import time
import numpy as np
import onnxruntime as ort
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "models/best.onnx"
IMAGE_DIR = Path("test_images")
OUTPUT_DIR = Path("runs/onnx_nms")

IMG_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

CLASS_NAMES = ["pothole", "water_puddle"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD ONNX
# ==========================================

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

print("=" * 60)
print("ONNX INFERENCE + NMS")
print("=" * 60)

# ==========================================
# PREPROCESSING
# ==========================================

def preprocess(image):
    h, w = image.shape[:2]

    scale = min(IMG_SIZE / w, IMG_SIZE / h)

    nw = int(round(w * scale))
    nh = int(round(h * scale))

    resized = cv2.resize(image, (nw, nh))

    canvas = np.full(
        (IMG_SIZE, IMG_SIZE, 3),
        114,
        dtype=np.uint8
    )

    pad_x = (IMG_SIZE - nw) // 2
    pad_y = (IMG_SIZE - nh) // 2

    canvas[
        pad_y:pad_y + nh,
        pad_x:pad_x + nw
    ] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    tensor = rgb.transpose(2, 0, 1)
    tensor = np.expand_dims(tensor, axis=0)

    tensor = tensor.astype(np.float32) / 255.0

    return tensor, scale, pad_x, pad_y

# ==========================================
# POSTPROCESSING + NMS
# ==========================================

def postprocess(
    output,
    original_shape,
    scale,
    pad_x,
    pad_y
):
    h, w = original_shape[:2]

    predictions = output[0].T

    boxes = predictions[:, :4]
    scores = predictions[:, 4:]

    class_ids = np.argmax(scores, axis=1)
    confidences = np.max(scores, axis=1)

    mask = confidences >= CONF_THRESHOLD

    boxes = boxes[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    if len(boxes) == 0:
        return []

    # Convert xywh to xyxy
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2

    # Remove letterbox padding and resize
    x1 = (x1 - pad_x) / scale
    y1 = (y1 - pad_y) / scale
    x2 = (x2 - pad_x) / scale
    y2 = (y2 - pad_y) / scale

    x1 = np.clip(x1, 0, w)
    y1 = np.clip(y1, 0, h)
    x2 = np.clip(x2, 0, w)
    y2 = np.clip(y2, 0, h)

    # OpenCV NMS
    results = []

    for class_id in np.unique(class_ids):

        indices = np.where(class_ids == class_id)[0]

        class_boxes = [
            [
                float(x1[i]),
                float(y1[i]),
                float(x2[i] - x1[i]),
                float(y2[i] - y1[i])
            ]
            for i in indices
        ]

        class_scores = confidences[indices].tolist()

        selected = cv2.dnn.NMSBoxes(
            class_boxes,
            class_scores,
            CONF_THRESHOLD,
            IOU_THRESHOLD
        )

        if len(selected) == 0:
            continue

        for idx in np.array(selected).flatten():

            i = indices[int(idx)]

            results.append({
                "box": [
                    int(x1[i]),
                    int(y1[i]),
                    int(x2[i]),
                    int(y2[i])
                ],
                "confidence": float(confidences[i]),
                "class_id": int(class_ids[i])
            })

    return results

# ==========================================
# RUN TEST
# ==========================================

image_files = []

for ext in ["*.jpg", "*.jpeg", "*.png"]:
    image_files.extend(IMAGE_DIR.glob(ext))

image_files = sorted(image_files)[:5]

if not image_files:
    raise RuntimeError(
        f"Tidak ada gambar di folder {IMAGE_DIR}"
    )

total_time = 0
total_detections = 0

for index, image_path in enumerate(image_files, 1):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Gagal membaca:", image_path)
        continue

    tensor, scale, pad_x, pad_y = preprocess(image)

    start = time.perf_counter()

    output = session.run(
        None,
        {input_name: tensor}
    )[0]

    inference_time = time.perf_counter() - start

    detections = postprocess(
        output,
        image.shape,
        scale,
        pad_x,
        pad_y
    )

    total_time += inference_time
    total_detections += len(detections)

    for det in detections:

        x1, y1, x2, y2 = det["box"]

        class_id = det["class_id"]
        confidence = det["confidence"]

        label = CLASS_NAMES[class_id]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"{label} {confidence:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    output_path = OUTPUT_DIR / f"result_{index}.jpg"

    cv2.imwrite(str(output_path), image)

    print("\n" + "-" * 45)
    print("Gambar       :", image_path.name)
    print("Deteksi      :", len(detections))
    print("Inference    :", f"{inference_time * 1000:.2f} ms")

    for det in detections:
        print(
            f"  {CLASS_NAMES[det['class_id']]} "
            f"| Confidence: {det['confidence']:.3f}"
        )

    print("Hasil        :", output_path)

# ==========================================
# SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("RINGKASAN PENGUJIAN")
print("=" * 60)

print("Jumlah gambar       :", len(image_files))
print("Total deteksi       :", total_detections)
print("Total inference     :", f"{total_time:.4f} detik")

if image_files:
    print(
        "Rata-rata inference :",
        f"{total_time / len(image_files) * 1000:.2f} ms"
    )

print("\nHasil tersimpan di:", OUTPUT_DIR)
