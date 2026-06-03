"""
YOLOv8 Vehicle Detection - FastAPI Backend
==========================================
Provides REST API endpoints for uploading images and running
YOLOv8 inference for vehicle detection.
"""

import os
import uuid
import time
import shutil
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import io

# ── Configuration ────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

# Ensure directories exist
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ── Load YOLOv8 Model ───────────────────────────────────────────────
# Check for custom best.pt first, then default yolov8n.pt
CUSTOM_MODEL_PATH = BASE_DIR / "model" / "best.pt"
DEFAULT_MODEL_PATH = BASE_DIR / "yolov8n.pt"

if CUSTOM_MODEL_PATH.exists():
    MODEL_PATH = CUSTOM_MODEL_PATH
    print(f"[INFO] Found custom-trained model. Loading: {MODEL_PATH}")
elif DEFAULT_MODEL_PATH.exists():
    MODEL_PATH = DEFAULT_MODEL_PATH
    print(f"[INFO] Custom model not found. Loading pretrained model: {MODEL_PATH}")
else:
    raise FileNotFoundError(
        f"No YOLO model found! Please ensure either '{CUSTOM_MODEL_PATH}' or '{DEFAULT_MODEL_PATH}' exists."
    )

model = YOLO(str(MODEL_PATH))
CLASS_NAMES = model.names  # {0: 'class_name', ...}
print(f"[INFO] Model loaded successfully. Classes: {CLASS_NAMES}")

# ── FastAPI App ──────────────────────────────────────────────────────
app = FastAPI(
    title="VehicleVision AI",
    description="YOLOv8-powered Vehicle Detection System",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


# ── Routes ───────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main frontend HTML page."""
    html_path = TEMPLATES_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/model-info")
async def get_model_info():
    """Return model metadata and class names."""
    return {
        "model_name": "YOLOv8n - Vehicle Detection",
        "classes": CLASS_NAMES,
        "num_classes": len(CLASS_NAMES),
        "input_size": 640,
    }


@app.post("/api/detect")
async def detect_vehicles(
    file: UploadFile = File(...),
    confidence: float = 0.25,
    iou: float = 0.45,
):
    """
    Upload an image and run YOLOv8 vehicle detection.
    Returns detection results including bounding boxes, classes, and confidence scores.
    """
    # Validate file type
    allowed_types = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. Allowed: {allowed_types}",
        )

    # Read and validate image
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        image = image.convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    # Generate unique filenames
    file_id = str(uuid.uuid4())[:8]
    original_ext = Path(file.filename).suffix or ".jpg"
    original_name = f"{file_id}_original{original_ext}"
    result_name = f"{file_id}_detected.jpg"

    # Save original image
    original_path = UPLOAD_DIR / original_name
    image.save(str(original_path))

    # Run YOLOv8 inference
    start_time = time.time()
    results = model.predict(
        source=image,
        conf=confidence,
        iou=iou,
        imgsz=640,
        verbose=False,
    )
    inference_time = round((time.time() - start_time) * 1000, 1)  # ms

    result = results[0]

    # Save annotated image
    annotated = result.plot()  # BGR numpy array
    annotated_image = Image.fromarray(annotated[..., ::-1])  # Convert BGR -> RGB
    result_path = RESULTS_DIR / result_name
    annotated_image.save(str(result_path), quality=95)

    # Extract detection details
    detections = []
    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = round(float(boxes.conf[i].item()), 3)
            bbox = boxes.xyxy[i].tolist()
            bbox = [round(v, 1) for v in bbox]

            detections.append({
                "class_id": cls_id,
                "class_name": CLASS_NAMES.get(cls_id, f"class_{cls_id}"),
                "confidence": conf,
                "bbox": {
                    "x1": bbox[0],
                    "y1": bbox[1],
                    "x2": bbox[2],
                    "y2": bbox[3],
                },
            })

    # Count detections per class
    class_counts = {}
    for det in detections:
        name = det["class_name"]
        class_counts[name] = class_counts.get(name, 0) + 1

    return {
        "success": True,
        "file_id": file_id,
        "original_image": f"/uploads/{original_name}",
        "result_image": f"/results/{result_name}",
        "inference_time_ms": inference_time,
        "total_detections": len(detections),
        "class_summary": class_counts,
        "detections": detections,
        "image_size": {
            "width": image.width,
            "height": image.height,
        },
    }


@app.post("/api/detect-batch")
async def detect_batch(files: List[UploadFile] = File(...)):
    """Process multiple images in a single request."""
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images per batch.")

    results_list = []
    for f in files:
        try:
            result = await detect_vehicles(file=f)
            results_list.append(result)
        except HTTPException as e:
            results_list.append({"success": False, "filename": f.filename, "error": e.detail})

    return {"batch_results": results_list, "total_processed": len(results_list)}


@app.delete("/api/clear-history")
async def clear_history():
    """Delete all uploaded and result images."""
    count = 0
    for d in [UPLOAD_DIR, RESULTS_DIR]:
        for f in d.iterdir():
            if f.is_file():
                f.unlink()
                count += 1
    return {"message": f"Cleared {count} files."}


# ── Run Server ───────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
