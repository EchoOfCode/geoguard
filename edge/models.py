# edge/models.py
import mediapipe as mp
import numpy as np
import cv2
from ultralytics import YOLO

class MediaPipePose:
    """Extract 33 body keypoints using MediaPipe Pose."""

    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,    # Lite model
            smooth_landmarks=True,
            min_detection_confidence=0.3,
        )

    def extract(self, frame):
        """
        Extract 33 keypoints (x, y, z) from input frame.
        Returns:
            keypoints: (33,3) float32 array in normalized coords
            confidences: (33,) float32 array of visibility
        """
        if frame is None:
            return None, None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        if results.pose_landmarks:
            lms = results.pose_landmarks.landmark
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
            confs = np.array([lm.visibility for lm in lms], dtype=np.float32)
            return keypoints, confs

        return None, None

class YOLODetector:
    """Detect persons and vehicles using YOLOv8."""

    def __init__(self, model_name="yolov8n.pt", use_gpu=False):
        try:
            self.model = YOLO(model_name)
            self.device = "0" if use_gpu else "cpu"
        except Exception as e:
            print("✗ YOLO load error:", e)
            self.model = None

    def detect(self, frame):
        """
        Returns:
            boxes: Nx4 [x1,y1,x2,y2]
            confs: N
            classes: N (COCO class ids)
        """
        if self.model is None or frame is None:
            return np.array([]), np.array([]), np.array([])

        results = self.model(frame, conf=0.5, verbose=False, device=self.device)

        boxes, confs, classes = [], [], []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                # 0=person, 2=car, 5=bus, 7=truck
                if cls in [0, 2, 5, 7]:
                    boxes.append(box.xyxy[0].cpu().numpy())
                    confs.append(float(box.conf[0]))
                    classes.append(cls)

        if not boxes:
            return np.array([]), np.array([]), np.array([])

        return np.array(boxes), np.array(confs), np.array(classes)

class SceneClassifier:
    """Simple scene classifier based on person count."""

    def __init__(self):
        pass

    def classify(self, num_persons: int) -> str:
        if num_persons == 0:
            return "empty"
        if num_persons < 3:
            return "active"
        return "crowded"
