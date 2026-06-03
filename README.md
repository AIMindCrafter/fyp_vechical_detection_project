
# VehicleVision AI — Real-time Vehicle Detection & Traffic Analytics Dashboard

VehicleVision AI is an intelligent deep learning-based traffic monitoring and analysis application developed as a Final Year Project (FYP). The system leverages **Ultralytics YOLOv8** for real-time vehicle detection/classification and a high-performance **FastAPI** backend to deliver a modern, interactive web-based dashboard with live telemetry and data distribution analytics.


<img width="1920" height="1920" alt="train_batch1" src="https://github.com/user-attachments/assets/4d0faa70-426e-48cf-be9a-320a2764b520" />


---

<img width="640" height="480" alt="vehicle_detection_result" src="https://github.com/user-attachments/assets/94ee0a04-1aeb-45be-9062-0bf750cc7553" />



---

## 🚀 Key Features

*   **Real-time YOLOv8 Inference**: Detects, bounds, and classifies multiple vehicle categories (e.g., cars, trucks, motorcycles, buses).
*   **Dual Model Configuration**: Automatically checks and loads your custom-trained model (`model/best.pt`); otherwise, falls back to the pretrained coco model (`yolov8n.pt`).
*   **Dynamic Hyperparameter Optimization**: Live sliders on the landing page to tune **Confidence Threshold** and **IoU (Intersection-over-Union) Threshold** prior to execution.
*   **Modern Analytics Dashboard**:
    *   **KPI Metrics**: Total objects detected, inference latency (ms), average detection confidence, and dominant traffic class.
    *   **Visual Side-by-Side Frames**: Interactive comparison of the raw source frame against the YOLOv8 annotated frame.
    *   **Interactive Distribution Chart**: Displays class breakdowns dynamically using Chart.js.
    *   **Telemetry Registry**: Table listing detection order, color-coded class badges, score indicators, and exact bounding box coordinates.
*   **Light-weight & Server-independent**: Full pure CSS/JS dashboard interface containing zero external node dependencies.

---

## 🛠️ Tech Stack

*   **Model**: YOLOv8 (Ultralytics)
*   **Backend Framework**: FastAPI (Python 3.8+)
*   **Frontend**: HTML5, Vanilla CSS, JS (Chart.js, ES6+)
*   **Machine Learning Engine**: PyTorch

---

## 📂 Repository Structure

```
Kashif_project/
├── app.py                  # FastAPI Backend API & routing
├── requirements.txt        # Python dependency manifest
├── .gitignore              # Rules for Git repository clean-ups
├── model/
│   └── best.pt             # Custom trained weights (if available)
├── templates/
│   └── index.html          # Clean layout dashboard landing interface
├── static/
│   ├── css/
│   │   └── style.css       # Clean dashboard styling (light mode)
│   └── js/
│       └── script.js       # Core dashboard operations & Chart.js logic
├── uploads/                # Temporary source file storage (git-ignored)
└── results/                # Annotated YOLO outputs (git-ignored)
```

---

## ⚡ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/vehiclevision-dashboard.git
cd vehiclevision-dashboard
```

### 2. Install dependencies
Ensure you have activated your preferred virtual/conda environment:
```bash
pip install -r requirements.txt
```

### 3. Run the application
Start the FastAPI server:
```bash
python app.py
```
Open your browser and navigate to **[http://localhost:8000](http://localhost:8000)** to launch the traffic analytics console.
