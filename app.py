from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI()

# Load trained model
model = YOLO("best.pt")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))

    results = model(image, conf=0.4)

    detections = []

    for r in results:
        boxes = r.boxes

        for box in boxes:
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            confidence = float(box.conf)
            class_id = int(box.cls)
            label = model.names[class_id]

            detections.append({
                "class": label,
                "confidence": confidence,
                "bbox": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                }
            })

    return {
        "detections": detections
    }