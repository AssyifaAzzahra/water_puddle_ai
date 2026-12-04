
from ultralytics import YOLO

def main():
    print("=" * 50)
    print("TRAINING YOLO11n - POTHOLE & PUDDLE")
    print("=" * 50)

    # Load model YOLO11 Nano
    model = YOLO("yolo11n.pt")

    # Training
    model.train(
        data="Water Puddles.yolo_detection/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        optimizer="auto",
        patience=20,
        seed=42,
        workers=4,
        project="runs/detect",
        name="yolo11n_pothole_puddle",
        exist_ok=True,
        save=True,
        plots=True,
        verbose=True
    )

    print("\nTraining selesai!")

if __name__ == "__main__":
    main()
