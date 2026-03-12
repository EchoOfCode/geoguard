from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class Keypoint(BaseModel):
    x: float
    y: float
    z: float = 0.0
    confidence: float = 1.0

class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0

class DetectedObject(BaseModel):
    type: str
    keypoints: Optional[List[List[float]]] = None
    bbox: Optional[List[float]] = None
    confidence: float = 1.0
    track_id: Optional[str] = None

class GeometricPacket(BaseModel):
    camera_id: str
    timestamp: str
    scene_type: str
    frame_rate: int
    objects: List[DetectedObject]

class Track(BaseModel):
    id: str
    keypoints: List[List[float]]
    confidence: float
    age: int
    velocity: Optional[List[float]] = None

class Alert(BaseModel):
    type: str
    track_id: str
    confidence: float
    timestamp: float
    message: str = ""

class Metrics(BaseModel):
    fps: float
    bandwidth_kbps: float
    active_objects: int
    alert_latency_ms: float
