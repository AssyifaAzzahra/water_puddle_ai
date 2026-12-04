
import ollama
from pathlib import Path

# ==========================================
# 1. KONFIGURASI MODEL DAN GAMBAR
# ==========================================

MODEL_NAME = "qwen2.5vl:3b"

IMAGE_PATH = Path("test_images/puddle_test.jpg")


# ==========================================
# 2. PERIKSA GAMBAR
# ==========================================

if not IMAGE_PATH.exists():
    print("ERROR: Gambar tidak ditemukan!")
    print("Lokasi:", IMAGE_PATH.resolve())
    raise SystemExit(1)

print("Gambar ditemukan:", IMAGE_PATH)


# ==========================================
# 3. PROMPT ANALISIS VLM
# ==========================================

prompt = """
Kamu adalah AI untuk analisis kondisi
genangan air pada jalan.

Tugas kamu adalah menganalisis gambar
yang diberikan.

Berikan hasil analisis dengan format:

1. Kondisi Genangan
Jelaskan kondisi genangan air yang terlihat.

2. Ukuran Genangan
Tentukan ukuran relatif genangan:
Kecil, Sedang, atau Besar.

3. Posisi Genangan
Jelaskan posisi genangan pada gambar.
Contohnya tengah jalan atau pinggir jalan.

4. Potensi Bahaya
Jelaskan potensi bahaya bagi pengendara
sepeda motor dan mobil.

5. Rekomendasi
Berikan saran kepada pengguna jalan.

Gunakan bahasa Indonesia yang mudah
dipahami.

Jangan mengarang informasi yang tidak
terlihat pada gambar.

Jangan memastikan kedalaman genangan
hanya dari tampilan visual.
"""


# ==========================================
# 4. KIRIM GAMBAR KE VLM
# ==========================================

print("\nMemulai analisis VLM...")
print("Model:", MODEL_NAME)

try:

    response = ollama.chat(
        model=MODEL_NAME,

        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [
                    str(IMAGE_PATH.resolve())
                ]
            }
        ],

        options={
            "temperature": 0.2
        }
    )

    # ======================================
    # 5. TAMPILKAN HASIL
    # ======================================

    result = response["message"]["content"]

    print("\n================================")
    print("HASIL ANALISIS WATER PUDDLE AI")
    print("================================")

    print(result)

    print("\n================================")
    print("ANALISIS SELESAI")
    print("================================")

except Exception as error:

    print("\nTERJADI KESALAHAN:")
    print(error)
