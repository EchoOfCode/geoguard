# edge/config.py
import os
from dotenv import load_dotenv

load_dotenv()

# Camera settings
CAMERA_SOURCE = 0        # 0 = default webcam
VIDEO_INPUT_PATH = None  #"E:/geoguard/data/video.mp4"

# Adaptive FPS settings
SCENE_FPS = {
    "empty": 3,
    "active": 15,
    "crowded": 30,
}

# Motion detection
MOTION_THRESHOLD = 0.01    # 1% pixels moving

# Privacy
DIFFERENTIAL_PRIVACY_EPSILON = 0.5
TRACK_ID_TTL = 30          # seconds

# Backend
BACKEND_URL = "http://127.0.0.1:8000"
INGEST_ENDPOINT = f"{BACKEND_URL}/ingest"

# Device
USE_GPU = True            # True if you want YOLO on GPU

# Logging
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "edge.log")

print("✓ Config loaded")
