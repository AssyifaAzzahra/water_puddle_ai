
from pathlib import Path
from collections import defaultdict, Counter
import random
import shutil

# =====================================================
# KONFIGURASI
# =====================================================

SOURCE = Path("Water Puddles.v1i.yolov11")
OUTPUT = Path("Water Puddles.yolo_detection")

SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

random.seed(SEED)

# =====================================================
# KONVERSI ANOTASI KE YOLO DETECTION
# =====================================================

def convert_annotation(label_path):
    converted = []

    for line_number, line in enumerate(
        label_path.read_text().splitlines(), 1
    ):
        parts = line.split()

        if not parts:
            continue

        cls = int(parts[0])
        values = [float(x) for x in parts[1:]]

        if cls not in [0, 1]:
            raise ValueError(f"Class tidak dikenal: {label_path}")

        # Bounding box YOLO
        if len(values) == 4:
            x, y, w, h = values

        # Polygon YOLO: ubah menjadi bounding box
        elif len(values) >= 6 and len(values) % 2 == 0:
            xs = values[0::2]
            ys = values[1::2]

            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)

            x = (x_min + x_max) / 2
            y = (y_min + y_max) / 2
            w = x_max - x_min
            h = y_max - y_min

        else:
            raise ValueError(
                f"Format anotasi tidak valid: "
                f"{label_path}, baris {line_number}"
            )

        if not all(0 <= v <= 1 for v in [x, y, w, h]):
            raise ValueError(f"Koordinat di luar batas: {label_path}")

        if w <= 0 or h <= 0:
            raise ValueError(f"Bounding box tidak valid: {label_path}")

        converted.append(
            f"{cls} {x:.8f} {y:.8f} {w:.8f} {h:.8f}"
        )

    if not converted:
        raise ValueError(f"Label kosong: {label_path}")

    return "\n".join(converted) + "\n"


# =====================================================
# AMBIL SEMUA GAMBAR DAN LABEL
# =====================================================

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} sudah ada. Jangan menimpa dataset sebelumnya."
    )

records = []

for split in ["train", "valid", "test"]:
    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    for image in image_dir.iterdir():
        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            raise FileNotFoundError(
                f"Label tidak ditemukan: {image.name}"
            )

        content = convert_annotation(label)

        classes = frozenset(
            int(line.split()[0])
            for line in content.splitlines()
        )

        records.append({
            "image": image,
            "label": content,
            "classes": classes
        })

if len(records) != 400:
    raise ValueError(
        f"Jumlah gambar tidak sesuai. Ditemukan {len(records)}, "
        "seharusnya 400."
    )

# =====================================================
# KELOMPOKKAN BERDASARKAN KOMBINASI KELAS
# =====================================================

groups = defaultdict(list)

for record in records:
    groups[record["classes"]].append(record)

print("\nDistribusi sebelum pembagian:")

for classes, items in groups.items():
    print(f"Kelas {sorted(classes)}: {len(items)} gambar")

# =====================================================
# STRATIFIED SPLIT 80:10:10
# =====================================================

splits = {
    "train": [],
    "valid": [],
    "test": []
}

for classes, items in groups.items():
    random.shuffle(items)

    total = len(items)

    n_train = round(total * 0.8)
    n_valid = round(total * 0.1)

    splits["train"].extend(items[:n_train])
    splits["valid"].extend(items[n_train:n_train + n_valid])
    splits["test"].extend(items[n_train + n_valid:])

# =====================================================
# SIMPAN DATASET BARU
# =====================================================

for split, items in splits.items():

    image_dir = OUTPUT / split / "images"
    label_dir = OUTPUT / split / "labels"

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for item in items:
        shutil.copy2(
            item["image"],
            image_dir / item["image"].name
        )

        label_path = label_dir / f"{item['image'].stem}.txt"
        label_path.write_text(item["label"])

# =====================================================
# BUAT DATA.YAML
# =====================================================

yaml_content = """path: .
train: train/images
val: valid/images
test: test/images

nc: 2
names:
  0: pothole
  1: puddle
"""

(OUTPUT / "data.yaml").write_text(yaml_content)

# =====================================================
# LAPORAN HASIL
# =====================================================

print("\n========== HASIL PEMBAGIAN ==========")

for split, items in splits.items():
    class_images = Counter()

    for item in items:
        for cls in item["classes"]:
            class_images[cls] += 1

    print(f"\n{split.upper()}")
    print("Total gambar:", len(items))
    print("Pothole:", class_images[0])
    print("Puddle:", class_images[1])

print("\nDataset berhasil dibuat!")
print("Lokasi:", OUTPUT.resolve())
print("Dataset asli tetap aman.")
