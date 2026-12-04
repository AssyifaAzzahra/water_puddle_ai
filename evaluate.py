
from ultralytics import YOLO

# Lokasi model terbaik
model_path = (
    "runs/detect/runs/detect/"
    "yolo11n_pothole_puddle/weights/best.pt"
)

# Lokasi dataset
data_path = "Water Puddles.yolo_detection/data.yaml"

print("=" * 60)
print("EVALUASI MODEL YOLO11n - DATA TEST")
print("=" * 60)

# Memuat model terbaik
model = YOLO(model_path)

# Evaluasi menggunakan data test
metrics = model.val(
    data=data_path,
    split="test",
    imgsz=640,
    batch=8,
    device=0,
    plots=True,
    project="runs/evaluation",
    name="yolo11n_test",
    exist_ok=True
)

# Menampilkan hasil evaluasi
print("\n" + "=" * 60)
print("HASIL EVALUASI MODEL")
print("=" * 60)

print(f"Precision   : {metrics.box.mp:.4f}")
print(f"Recall      : {metrics.box.mr:.4f}")
print(f"mAP50       : {metrics.box.map50:.4f}")
print(f"mAP50-95    : {metrics.box.map:.4f}")

print("\n=== HASIL PER KELAS ===")

names = model.names
box = metrics.box

for i, class_id in enumerate(box.ap_class_index):
    print(f"\nKelas: {names[int(class_id)]}")
    print(f"Precision : {box.p[i]:.4f}")
    print(f"Recall    : {box.r[i]:.4f}")
    print(f"mAP50     : {box.ap50[i]:.4f}")
    print(f"mAP50-95  : {box.ap[i]:.4f}")

print("\nEvaluasi selesai!")
