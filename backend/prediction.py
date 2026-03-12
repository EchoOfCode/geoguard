import numpy as np
import time

class PredictionEngine:
    def __init__(self, restricted_zones=None, loiter_threshold=0.1, loiter_duration=5):
        self.restricted_zones = restricted_zones or []
        self.loiter_threshold = loiter_threshold
        self.loiter_duration = loiter_duration
        self.loiter_start = {}
    
    def detect_fall(self, track):
        if track.keypoints is None or len(track.keypoints) < 24:
            return False
        
        keypoints = track.keypoints
        try:
            shoulders = keypoints[[11, 12]].mean(axis=0)
            hips = keypoints[[23, 24]].mean(axis=0)
            body_vector = hips - shoulders
            
            vertical = abs(body_vector[1])
            horizontal = abs(body_vector[0])
            return horizontal > vertical * 2
        except:
            return False
    
    def detect_loitering(self, track):
        if len(track.position_history) < 2:
            return False
        
        times = np.array([t for t, _ in track.position_history])
        positions = np.array([p for _, p in track.position_history])
        
        if times[-1] - times[0] < 1.0:
            return False
        
        deltas = np.diff(positions, axis=0)
        distances = np.linalg.norm(deltas, axis=1)
        time_diffs = np.diff(times)
        velocities = distances / (time_diffs + 1e-6)
        mean_velocity = velocities.mean()
        
        if mean_velocity < self.loiter_threshold:
            if track.id not in self.loiter_start:
                self.loiter_start[track.id] = time.time()
            loiter_time = time.time() - self.loiter_start[track.id]
            return loiter_time > self.loiter_duration
        else:
            self.loiter_start.pop(track.id, None)
            return False
    
    def predict_trajectory(self, track, horizon=5.0):
        if len(track.position_history) < 2:
            return []
        
        times = np.array([t for t, _ in track.position_history])
        positions = np.array([p for _, p in track.position_history])
        
        dt = times[-1] - times[0]
        if dt < 0.1:
            return []
        
        velocity = (positions[-1] - positions[0]) / dt
        
        predictions = []
        for tau in np.linspace(0.5, horizon, 10):
            pred_pos = positions[-1] + velocity * tau
            predictions.append(pred_pos)
        
        return predictions
    
    def check_zone_intrusion(self, predictions, zone_poly):
        if len(predictions) < 2:
            return False
        return False  # Simplified for MVP
    
    def predict(self, tracks):
        alerts = []
        for track in tracks:
            if self.detect_fall(track):
                alerts.append({
                    "type": "fall",
                    "track_id": track.id,
                    "confidence": 0.85,
                    "timestamp": time.time(),
                    "message": f"Fall detected for {track.id}"
                })
            
            if self.detect_loitering(track):
                alerts.append({
                    "type": "loiter",
                    "track_id": track.id,
                    "confidence": 0.70,
                    "timestamp": time.time(),
                    "message": f"Loitering detected for {track.id}"
                })
        return alerts
