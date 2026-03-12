# GeoGuard: Privacy-Preserving Edge Video Analytics

GeoGuard is a privacy-first, high-performance edge computing solution for real-time video analytics. It is designed to perform human detection and tracking at the edge while strictly preserving subject privacy. Instead of transmitting identifiable video feeds (raw pixels), GeoGuard processes the frames locally, extracts geometric keypoints (stick figures) and bounding boxes, and securely transmits only this metadata to the backend server.

The system is optimized for **30+ FPS** performance by employing intelligent frame-skipping and differential privacy techniques, making it suitable for security monitoring, fall detection, and loitering alerts without compromising privacy.

---

##  Key Features

- ** Privacy-First Architecture**: Only geometric data (keypoints, bounding boxes) leaves the edge device. No raw human pixels are ever transmitted to the backend. What is captured locally is heavily blurred or rendered as stick figures even in local debug views.
- ** High-Performance (30+ FPS)**: Uses adaptive scene classification (empty, active, busy) to dynamically adjust processing FPS and save bandwidth.
- ** Differential Privacy Integration**: Adds privacy-preserving noise to the extracted keypoints before transmission.
- ** Fall & Loiter Detection**: The backend `PredictionEngine` analyzes the geometry tracks to trigger real-time alerts.
- ** Real-Time Visualization**: Provides a live `matplotlib` or UI visualization of tracked stick figures, movement trails, and flashing hazard alerts.
- ** SQLite Alerts Database**: Persists triggered alerts (e.g., fall, loiter) complete with timestamps and track IDs.
- ** WebSocket & REST API**: Full backend API (`/ingest`, `/health`, `/ws`) for seamless integration with external dashboard fronts.
- ** Multi-Node Ready**: Easily decouple the edge camera nodes from the centralized backend server across local or external networks.

---

##  System Architecture & Directory Structure

GeoGuard splits its operations into two primary domains: **Edge** and **Backend**.

```text
geoguard/
├── backend/                ← Centralized Server (FastAPI + Tracking)
│   ├── app.py              ← Main FastAPI backend server
│   ├── tracking.py         ← Re-identification & geometry tracking
│   ├── prediction.py       ← Fall/loiter physics analysis engine
│   ├── db.py               ← SQLite database operations
│   ├── requirements.txt    
│   └── install.bat         
├── edge/                   ← Camera node (YOLO + MediaPipe + Privacy)
│   ├── main.py             ← Edge pipeline capture & processing
│   ├── config.py           ← Edge configuration (Camera, Endpoints)
│   ├── models.py           
│   ├── privacy.py          ← Differential privacy and frame wiping
│   └── requirements.txt    
├── data/
├── config/
├── snapshots/              ← Local storage for auto-generated (blurred) event logs
├── run.bat                 ← Master startup script
└── install-all.bat         ← Master dependency installation script
```

### The Edge Pipeline (`edge/main.py`)
1. **Capture**: Grabs frames from a webcam or video file.
2. **Motion Detection**: Quickly drops frames if no motion is detected.
3. **Detection**: Runs YOLOv8 (`ultralytics`) to locate people and vehicles.
4. **Pose Extraction**: Uses `MediaPipe` to map 33 human skeletal keypoints.
5. **Privatization & Wiping**: Blurs identities, adds Differential Privacy noise to skeleton coordinates, and aggressively wipes raw frame memory from RAM.
6. **Transmission**: Packages metadata into JSON and `POST`s it to the Backend.

### The Backend Pipeline (`backend/app.py`)
1. **Ingestion**: Receives metadata from edge nodes on `/ingest`.
2. **Tracking**: Re-identifies entities frame-to-frame.
3. **Prediction**: Evaluates tracks for anomalies (e.g., rapid height drop = fall).
4. **Storage**: Logs alerts to DB.
5. **Broadcasting**: Streams active tracks and alerts to connected web clients via WebSockets.

---

##  Quick Start Guide

### Prerequisites
- Python 3.8+
- Webcam (or video file)
- *Optional but Recommended:* NVIDIA GPU configured with CUDA for accelerated YOLO inference.

### Option 1: One-Click Startup (Windows)
For the fastest setup on a single machine:
```powershell
# 1. Open a terminal in the geoguard root directory
cd geoguard

# 2. Install all dependencies (Backend + Edge)
.\install-all.bat

# 3. Start both Edge and Backend processes simultaneously
.\run.bat
```

### Option 2: Manual / Multi-Node Startup
Perfect for deploying the Edge and Backend on completely separate laptops or computing units.

#### 1. Start the Backend Server (Machine 1)
```powershell
cd geoguard/backend
pip install -r requirements.txt
python app.py
# The server will start on http://127.0.0.1:8000
```
> *Note:* To expose the backend to other machines on the network, update the `app.py` or run module to bind to `0.0.0.0`.

#### 2. Start the Edge Node (Machine 2)
```powershell
cd geoguard/edge
pip install -r requirements.txt

# (Optional) Edit config.py to point BACKEND_URL to the Backend machine's IP
# Example: INGEST_ENDPOINT = "http://192.168.1.105:8000/ingest"

python main.py
```

---

##  Configuration

Control GeoGuard's behavior by modifying `edge/config.py`:

| Variable                       | Description                                                                 | Default Value                    |
|--------------------------------|-----------------------------------------------------------------------------|----------------------------------|
| `INGEST_ENDPOINT`              | The HTTP endpoint of the backend server.                                     | `"http://127.0.0.1:8000/ingest"` |
| `CAMERA_SOURCE`                | Video device ID (0 for default webcam) or IP streaming link.                | `0`                              |
| `VIDEO_INPUT_PATH`             | Optional path to an MP4 file. If set, overrides `CAMERA_SOURCE`.            | `""`                             |
| `MOTION_THRESHOLD`             | Minimum pixel intensity change required to process a frame.                 | `0.005`                          |
| `DIFFERENTIAL_PRIVACY_EPSILON` | Strength of privacy noise injected into keypoints (lower = more private).   | `1.0`                            |
| `USE_GPU`                      | Enable to run YOLO on CUDA devices.                                          | `False`                          |

---

##  API Reference

The backend FastAPI server provides the following endpoints:

- **`GET /health`**
  Check the status of the backend API.
  ```json
  { "status": "ok" }
  ```

- **`POST /ingest`**
  Used by Edge nodes to forward geometry and metadata.
  *Payload:* JSON object containing `camera_id`, `timestamp`, `scene_type`, `frame_rate`, and `objects` (bboxes, keypoints).

- **`WS /ws`**
  WebSocket endpoint for real-time frontend integration. Streams active live tracks, system metrics, and active alerts.

---

## 🛠 Troubleshooting

**1. `ModuleNotFoundError` on Startup**
Ensure you have run `pip install -r requirements.txt` in the respective directories (`edge` and `backend`), or use the `install-all.bat` script. 

**2. Cannot connect to 127.0.0.1:8000**
The backend server isn't running. In a separate terminal, navigate to `backend/` and run `python app.py`.

**3. Edge script exits with "Cannot open camera"**
Check if another application (like Zoom or OBS) is using your webcam. If using an external camera, try changing `CAMERA_SOURCE` in `config.py` to `1` or `2`.

**4. Low FPS Processing**
If you have a dedicated GPU, make sure you configure PyTorch with CUDA support and set `USE_GPU = True` in `edge/config.py`.

---

##  Data Privacy & Storage

All data storage is handled purely on the Backend, and stored data only contains geometric anomalies—never raw video. 

- **Edge Wiping:** The script uses deep memory wipes (`safe_overwrite_frame()`) to delete capturing cache instantly following pose extraction. 
- **Database (`geoguard.db`):** Lightweight SQLite database saving historical alerts (timestamps, event type tracking IDs) for metric analysis.
- **Snapshots:** Generated privacy logs only save fully anonymized, securely blurred tracking boxes in `snapshots/track_X/`.
