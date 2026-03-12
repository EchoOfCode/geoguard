# edge/main.py
import cv2
import json
import time
import logging
import aiohttp
import asyncio
import numpy as np
import signal
from typing import List, Optional, Tuple, Any



try:
    from privacy import delete_frame_from_memory, privatize_features
except Exception:
    def delete_frame_from_memory(frame):

        try:
            if frame is not None:
                frame[:] = 0
        except Exception:
            pass
        return None


    def privatize_features(features, epsilon=1.0):

        return features



try:
    from config import (
        CAMERA_SOURCE,
        VIDEO_INPUT_PATH,
        SCENE_FPS,
        MOTION_THRESHOLD,
        DIFFERENTIAL_PRIVACY_EPSILON,
        INGEST_ENDPOINT,
        USE_GPU,
        LOG_FILE,
    )
except Exception:
    CAMERA_SOURCE = 0
    VIDEO_INPUT_PATH = ""
    SCENE_FPS = {"empty": 1, "active": 10, "busy": 30}
    MOTION_THRESHOLD = 0.005
    DIFFERENTIAL_PRIVACY_EPSILON = 1.0
    INGEST_ENDPOINT = "http://127.0.0.1:8000/ingest"
    USE_GPU = False
    LOG_FILE = "edge.log"


# Ultralitycs and MediaPipe imports inside try blocks to provide clearer errors
try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None
    print("Warning: ultralytics.YOLO not available. Install 'ultralytics' for YOLO detection.", e)


try:
    import mediapipe as mp
except Exception:
    mp = None
    print("Warning: mediapipe not available. Install 'mediapipe' for pose extraction.")



# ------------------------------------------------
# Logging
# ------------------------------------------------
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


print("=" * 60)
print("GeoGuard - Edge Pipeline (patched, debug-ready)")
print("=" * 60)



# ------------------------------------------------
# YOLO wrapper
# ------------------------------------------------
class YOLODetector:
    def __init__(self, model_name: str = "yolov8n.pt", use_gpu: bool = False):
        if YOLO is None:
            raise RuntimeError("YOLO (ultralytics) is required but not installed.")
        self.model = YOLO(model_name)
        # if user wants GPU and available, rely on ultralytics to use device auto
        if use_gpu:
            try:
                self.model.to("cuda")
            except Exception:
                pass


    def detect(self, frame: np.ndarray, conf_thresh: float = 0.45):
        """
        Run YOLO on frame.
        Returns lists: boxes (x1,y1,x2,y2), confs, classes
        Boxes are in pixel coords.
        """
        try:
            results = self.model.predict(source=frame, conf=conf_thresh, verbose=False)
            boxes = []
            confs = []
            classes = []
            for r in results:
                for box in r.boxes:
                    xyxy = box.xyxy[0].tolist()
                    # ultralytics returns floats in pixel coordinates
                    boxes.append([float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])])
                    confs.append(float(box.conf[0]) if hasattr(box, "conf") else 0.0)
                    # class id
                    classes.append(int(box.cls[0]) if hasattr(box, "cls") else 0)
            return boxes, confs, classes
        except Exception as e:
            logger.exception(f"YOLO detection failed: {e}")
            return [], [], []



# MediaPipe Pose wrapper (single-person per crop)

class MediaPipePose:
    def __init__(self, model_complexity: int = 1, min_det_conf: float = 0.5, min_track_conf: float = 0.5):
        if mp is None:
            raise RuntimeError("mediapipe is required but not installed.")
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=min_det_conf,
            min_tracking_confidence=min_track_conf,
        )


    def extract_from_crop(self, crop: np.ndarray, offset: Tuple[int, int] = (0, 0)):
        """
        Run pose on crop and convert landmarks to full-frame normalized coords.
        Returns:
          landmarks: numpy array shape (N,3) with (x_norm, y_norm, visibility) relative to full frame
          confidence: average visibility (or 0)
        Note: offset is (off_x, off_y) pixel coords of crop top-left in full frame.
        """
        if crop is None or crop.size == 0:
            return None, 0.0
        h, w = crop.shape[:2]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        if not res.pose_landmarks:
            return None, 0.0
        lm = res.pose_landmarks.landmark
        out = []
        confs = []
        off_x, off_y = offset

        for p in lm:

            x_full = (p.x * w + off_x)
            y_full = (p.y * h + off_y)
            out.append([x_full, y_full, p.visibility])
            confs.append(p.visibility)

        return np.array(out), float(np.mean(confs) if confs else 0.0)


    def extract(self, frame: np.ndarray):
        """
        Convenience: run pose on full frame, return landmarks in pixel coords.
        """
        if frame is None or frame.size == 0:
            return None, 0.0
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        if not res.pose_landmarks:
            return None, 0.0
        lm = res.pose_landmarks.landmark
        out = []
        confs = []
        for p in lm:
            out.append([int(p.x * w), int(p.y * h), p.visibility])
            confs.append(p.visibility)
        return np.array(out), float(np.mean(confs) if confs else 0.0)




# Simple SceneClassifier

class SceneClassifier:
    def __init__(self):
        # a simple threshold-based classifier
        pass


    def classify(self, num_persons: int):
        if num_persons == 0:
            return "empty"
        elif num_persons == 1:
            return "active"
        else:
            return "busy"




# Helpers

def safe_overwrite_frame(frame: Optional[np.ndarray]) -> None:
    """
    Overwrite frame memory with zeros (best-effort).
    """
    try:
        if frame is not None:
            frame[:] = 0
    except Exception as e:
        logger.debug(f"Failed to overwrite frame memory: {e}")



def crop_with_padding(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, pad: int = 16) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = frame.shape[:2]
    x1c = max(0, int(x1 - pad))
    y1c = max(0, int(y1 - pad))
    x2c = min(w - 1, int(x2 + pad))
    y2c = min(h - 1, int(y2 + pad))
    return frame[y1c:y2c, x1c:x2c], (x1c, y1c)



def debug_print_persons(boxes: List[Any], box_confs: Optional[List[float]], box_classes: Optional[List[int]], people_keypoints: List[np.ndarray]):
    try:
        print("=== DEBUG: detection summary ===")
        print(f" boxes found: {len(boxes)}")
        print(f" box_confs: {'None' if box_confs is None else len(box_confs)}; classes: {'None' if box_classes is None else len(box_classes)}")
        for i, b in enumerate(boxes[:5]):
            conf = (box_confs[i] if box_confs is not None and i < len(box_confs) else 'NA')
            cls = (box_classes[i] if box_classes is not None and i < len(box_classes) else 'NA')
            print(f"  box[{i}] = {np.round(np.array(b).astype(float), 2)} conf={conf} cls={cls}")
        print(f" people_keypoints list length: {len(people_keypoints)}")
        for i, kp in enumerate(people_keypoints[:3]):
            arr = np.asarray(kp)
            print(f"  kp[{i}] shape: {arr.shape}; sample: {arr.flatten()[:10]}")
        print("=== END DEBUG ===\n")
    except Exception as e:
        print(f"DEBUG print failed: {e}")




# Privacy view (strong visible blur + stick overlay)

def draw_privacy_view_debug(frame: np.ndarray, people_keypoints: List[np.ndarray], boxes: List[Any]):
    """
    Robust privacy view:
      - If people_keypoints provided, blur around their keypoint bounding boxes + draw sticks.
      - If missing or malformed, blur by YOLO person boxes (visible strong blur).
    """
    if frame is None:
        return
    disp = frame.copy()
    h, w = disp.shape[:2]


    used_kp = False
    if people_keypoints:
        try:
            color = (255, 200, 200)
            for k in people_keypoints:
                k = np.asarray(k)
                if k.size == 0:
                    continue


                # Accept pixel coords or normalized-ish coords (>1 => pixel)
                if k.max() <= 3.0:
                    xs = (k[:, 0] * w).astype(int)
                    ys = (k[:, 1] * h).astype(int)
                    vis = (k[:, 2] if k.shape[1] > 2 else np.ones(len(xs)))
                else:
                    xs = k[:, 0].astype(int)
                    ys = k[:, 1].astype(int)
                    vis = (k[:, 2] if k.shape[1] > 2 else np.ones(len(xs)))


                # skip if no visible joints
                if vis.max() <= 0:
                    continue


                mask = vis > 0.2
                if mask.any():
                    x1, x2 = int(xs[mask].min()), int(xs[mask].max())
                    y1, y2 = int(ys[mask].min()), int(ys[mask].max())
                else:
                    x1, x2 = int(xs.min()), int(xs.max())
                    y1, y2 = int(ys.min()), int(ys.max())


                pad = int(max(20, 0.08 * (y2 - y1 + 1)))
                x1b = max(0, x1 - pad)
                y1b = max(0, y1 - pad)
                x2b = min(w - 1, x2 + pad)
                y2b = min(h - 1, y2 + pad)


                roi = disp[y1b:y2b, x1b:x2b]
                if roi.size > 0:
                    # Force very visible blur
                    blurred = cv2.blur(roi, (85, 85))
                    blurred = cv2.GaussianBlur(blurred, (75, 75), 0)
                    disp[y1b:y2b, x1b:x2b] = blurred
                    cv2.rectangle(disp, (x1b, y1b), (x2b, y2b), (0, 255, 255), 3)


                # draw joints and simple skeleton
                for xi, yi, vi in zip(xs, ys, vis):
                    if vi > 0.2:
                        cv2.circle(disp, (int(xi), int(yi)), 4, color, -1)


                connections = [
                    (11, 13), (13, 15),
                    (12, 14), (14, 16),
                    (11, 12),
                    (23, 25), (25, 27),
                    (24, 26), (26, 28),
                    (23, 24),
                ]
                for i, j in connections:
                    if i < len(xs) and j < len(xs) and vis[i] > 0.2 and vis[j] > 0.2:
                        cv2.line(disp, (int(xs[i]), int(ys[i])), (int(xs[j]), int(ys[j])), color, 2)


            cv2.putText(
                disp,
                "Background kept; humans blurred + stick figures only (KP)",
                (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("GeoGuard Privacy View", disp)
            used_kp = True
        except Exception as e:
            logger.debug(f"keypoint privacy path failed: {e}")


    if not used_kp:

        try:
            for box in boxes:
                try:
                    x1, y1, x2, y2 = map(int, box)
                except Exception:
                    # try normalized
                    try:
                        x1 = int(box[0] * w); y1 = int(box[1] * h)
                        x2 = int(box[2] * w); y2 = int(box[3] * h)
                    except Exception:
                        continue
                pad = int(max(20, 0.05 * (y2 - y1 + 1)))
                x1b = max(0, x1 - pad); y1b = max(0, y1 - pad)
                x2b = min(w - 1, x2 + pad); y2b = min(h - 1, y2 + pad)


                roi = disp[y1b:y2b, x1b:x2b]
                if roi.size > 0:
                    blurred = cv2.blur(roi, (85, 85))
                    blurred = cv2.GaussianBlur(blurred, (75, 75), 0)
                    disp[y1b:y2b, x1b:x2b] = blurred
                    cv2.rectangle(disp, (x1b, y1b), (x2b, y2b), (0, 255, 255), 3)


            cv2.putText(
                disp,
                "Background kept; humans blurred by YOLO boxes (fallback)",
                (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("GeoGuard Privacy View", disp)
        except Exception as e:
            logger.exception(f"draw_privacy_view_debug failed: {e}")
            cv2.imshow("GeoGuard Privacy View", frame)


# Edge pipeline

class EdgePipeline:
    def __init__(self, camera_source=CAMERA_SOURCE):
        print(f"\n[1] Initializing camera: {camera_source}")
        self.cap = cv2.VideoCapture(camera_source)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera / video source")


        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps_native = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        print(f"  ✓ Camera: {self.width}x{self.height} @ {self.fps_native:.1f} FPS")


        print("\n[2] Loading models")
        self.pose = MediaPipePose()
        print("  ✓ MediaPipe Pose loaded")
        self.yolo = YOLODetector(use_gpu=USE_GPU)
        print("  ✓ YOLO detector loaded")
        self.scene_cls = SceneClassifier()
        print("  ✓ Scene classifier ready")


        self.bg_sub = cv2.createBackgroundSubtractorMOG2()


        self.scene_type = "empty"
        self.current_fps = SCENE_FPS.get(self.scene_type, 1)
        self.last_scene_update = time.time()
        self.frame_count = 0
        self.bytes_sent = 0
        self._stopping = False


        print("\n[3] Backend config")
        print(f"  Endpoint: {INGEST_ENDPOINT}")
        print(f"  Privacy epsilon: {DIFFERENTIAL_PRIVACY_EPSILON}")
        print("\n✓ Pipeline initialized. Starting capture...\n")


        try:
            loop = asyncio.get_event_loop()
            loop.add_signal_handler(signal.SIGINT, lambda: asyncio.create_task(self.stop()))
            loop.add_signal_handler(signal.SIGTERM, lambda: asyncio.create_task(self.stop()))
        except Exception:
            pass


    async def stop(self):
        self._stopping = True


    def detect_motion(self, frame: np.ndarray) -> bool:
        fg = self.bg_sub.apply(frame)
        motion_ratio = cv2.countNonZero(fg) / (fg.size + 1e-6)
        return motion_ratio > MOTION_THRESHOLD


    def _try_pose_from_crop_or_full(self, frame: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[Optional[np.ndarray], float]:
        x1, y1, x2, y2 = box
        try:
            cropped, (off_x, off_y) = crop_with_padding(frame, x1, y1, x2, y2, pad=16)
            if cropped.size == 0:
                return None, 0.0
            # Prefer crop-based pose (improves multi-person)
            if hasattr(self.pose, "extract_from_crop"):
                # resize crop to a reasonable size to help detection (MediaPipe works well on ~480-640 px)
                H, W = cropped.shape[:2]
                target_w = 640
                scale = 1.0
                if W < target_w:
                    scale = target_w / float(W)
                    resized = cv2.resize(cropped, (int(W * scale), int(H * scale)))
                    # compute new offset in full frame scaling
                    kp, conf = self.pose.extract_from_crop(resized, offset=(off_x, off_y))
                    # if kp are returned in full-frame absolute pixels we are fine; otherwise adjust
                    return kp, conf
                else:
                    kp, conf = self.pose.extract_from_crop(cropped, offset=(off_x, off_y))
                    return kp, conf
            else:
                # fallback to full-frame single-person extract
                if hasattr(self.pose, "extract"):
                    kp_full, conf = self.pose.extract(frame)
                    if kp_full is not None:
                        arr = np.asarray(kp_full)
                        if arr.shape[1] >= 2:
                            cx = int(arr[:, 0].mean())
                            cy = int(arr[:, 1].mean())
                            if x1 <= cx <= x2 and y1 <= cy <= y2:
                                return kp_full, conf
                return None, 0.0
        except Exception as e:
            logger.debug(f"_try_pose_from_crop_or_full failed: {e}")
            return None, 0.0


    def process_frame(self, frame: np.ndarray) -> Optional[dict]:
        if frame is None:
            return None


        has_motion = self.detect_motion(frame)


        boxes, box_confs, box_classes = self.yolo.detect(frame)
        boxes = boxes or []
        box_confs = box_confs or []
        box_classes = box_classes or []


        # people indices (COCO person class=0)
        people_indices = [i for i, cls in enumerate(box_classes) if int(cls) == 0] if box_classes else []


        if time.time() - self.last_scene_update > 1.0:
            num_persons_est = len(people_indices)
            self.scene_type = self.scene_cls.classify(num_persons_est)
            self.current_fps = SCENE_FPS.get(self.scene_type, self.current_fps)
            self.last_scene_update = time.time()


        people_keypoints_normed = []
        people_confidences = []


        # extract poses per person bbox
        for pidx in people_indices:
            try:
                b = boxes[pidx]
                # If normalized, scale to pixel coords
                if max(b) <= 1.05:
                    x1 = int(b[0] * self.width); y1 = int(b[1] * self.height)
                    x2 = int(b[2] * self.width); y2 = int(b[3] * self.height)
                else:
                    x1, y1, x2, y2 = map(int, b)
                kp, conf = self._try_pose_from_crop_or_full(frame, (x1, y1, x2, y2))
                if kp is not None:
                    # ensure numpy array
                    people_keypoints_normed.append(np.asarray(kp))
                    people_confidences.append(conf)
            except Exception as e:
                logger.debug(f"Person pose loop error: {e}")
                continue


        # Draw privacy view before deletion
        draw_privacy_view_debug(frame, people_keypoints_normed, [boxes[i] for i in people_indices] if people_indices else [])


        debug_print_persons(boxes, box_confs, box_classes, people_keypoints_normed)


        # Securely wipe frame and delete
        try:
            safe_overwrite_frame(frame)
            frame = delete_frame_from_memory(frame)
            if frame is not None:
                safe_overwrite_frame(frame)
            frame = None
        except Exception as e:
            logger.warning(f"Failed to securely delete frame from memory: {e}")
            frame = None


        # Build objects packet
        objects = []
        for kp, conf in zip(people_keypoints_normed, people_confidences):
            try:
                kp_noisy = privatize_features(kp.tolist(), epsilon=DIFFERENTIAL_PRIVACY_EPSILON)
            except Exception:
                try:
                    kp_noisy = privatize_features(np.asarray(kp).tolist(), epsilon=DIFFERENTIAL_PRIVACY_EPSILON)
                except Exception as e:
                    logger.debug(f"privatize_features fallback failed: {e}")
                    kp_noisy = kp.tolist()
            avg_conf = float(conf) if conf is not None else 0.0
            objects.append(
                {
                    "type": "person",
                    "keypoints": kp_noisy,
                    "confidence": avg_conf,
                    "track_id": None,
                }
            )


        for i, cls in enumerate(box_classes):
            if int(cls) != 0:
                box = boxes[i]
                try:
                    bbox = [int(x) for x in box]
                except Exception:
                    bbox = [int(box[0] * self.width), int(box[1] * self.height), int(box[2] * self.width), int(box[3] * self.height)]
                conf = float(box_confs[i]) if i < len(box_confs) else 0.0
                objects.append(
                    {
                        "type": "vehicle",
                        "bbox": bbox,
                        "confidence": conf,
                        "cls": int(cls),
                    }
                )


        pkt = {
            "camera_id": "cam_01",
            "timestamp": time.time(),
            "scene_type": self.scene_type,
            "frame_rate": self.current_fps,
            "objects": objects,
        }


        data = json.dumps(pkt).encode("utf-8")
        self.bytes_sent += len(data)
        return pkt


    async def run(self):
        print("=" * 50)
        print("Starting edge capture loop...")
        print("Press 'q' in the GeoGuard Privacy View window to quit.")
        print("=" * 50)


        async with aiohttp.ClientSession() as session:
            while not self._stopping:
                ret, frame = self.cap.read()
                if not ret:
                    print("\n✗ Camera/video ended")
                    break


                self.frame_count += 1


                target_fps = max(1, int(self.current_fps))
                skip_interval = max(1, int(round(self.fps_native / target_fps)))


                if (self.frame_count % skip_interval) != 0:
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue


                pkt = None
                try:
                    pkt = self.process_frame(frame)
                except Exception as e:
                    logger.exception(f"Error processing frame: {e}")


                if pkt:
                    try:
                        async with session.post(INGEST_ENDPOINT, json=pkt, timeout=5) as resp:
                            if resp.status != 200:
                                logger.warning(f"Backend responded with status {resp.status}")
                    except Exception as e:
                        logger.warning(f"Send error: {e}")


                if self.frame_count % 60 == 0:
                    elapsed = max(1.0, time.time())
                    bw_kb = self.bytes_sent / elapsed / 1024.0
                    print(
                        f"[Edge] FPS target={self.current_fps} | Scene={self.scene_type} | "
                        f"Bandwidth≈{bw_kb:.2f} KB/s",
                        end="\r",
                    )


                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break


        try:
            self.cap.release()
        except Exception:
            pass
        cv2.destroyAllWindows()
        print("\n✓ Edge pipeline stopped")



def main():
    src = VIDEO_INPUT_PATH if VIDEO_INPUT_PATH else CAMERA_SOURCE
    pipeline = EdgePipeline(camera_source=src)
    asyncio.run(pipeline.run())



if __name__ == "__main__":
    main()