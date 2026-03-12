# config/settings.py

import os
from dotenv import load_dotenv

load_dotenv()

# Camera settings
CAMERA_SOURCE = 0  # 0 for webcam, or path to video file
ADAPTIVE_FPS = {
    "empty": 1,
    "active": 10,
    "crowded": 30
}

# Privacy settings
DIFFERENTIAL_PRIVACY_EPSILON = 0.5
TRACK_ID_TTL = 30  # seconds before ID expires

# Backend settings
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"

# WebSocket settings
WEBSOCKET_URL = f"ws://{BACKEND_HOST}:{BACKEND_PORT}/ws"

# Restricted zones (example)
RESTRICTED_ZONES = [
    {
        "name": "Zone A",
        "points": [[100, 100], [300, 100], [300, 300], [100, 300]]
    }
]

# Database
DB_PATH = "data/geoguard.db"

# Logging
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
