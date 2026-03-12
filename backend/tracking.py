import time
import uuid
import numpy as np
from scipy.spatial.distance import cosine
from collections import defaultdict, deque

class Track:
    def __init__(self, keypoints, confidence):
        self.id = str(uuid.uuid4())[:8]
        self.keypoints = np.array(keypoints) if keypoints is not None and len(keypoints) > 0 else None
        self.confidence = float(confidence) if confidence is not None else 0.0
        self.created_at = time.time()
        self.last_seen = time.time()
        self.age = 0
        self.position_history = deque(maxlen=20)
    
    def is_expired(self, ttl=30):
        return time.time() - self.last_seen > ttl
    
    def get_centroid(self):
        if self.keypoints is None or len(self.keypoints) < 24:
            return None
        torso_points = self.keypoints[[11, 12, 23, 24]]
        return torso_points.mean(axis=0)[:2]
    
    def update_position_history(self):
        centroid = self.get_centroid()
        if centroid is not None:
            self.position_history.append((time.time(), centroid))
    
    def to_dict(self):
        return {
            "id": self.id,
            "keypoints": self.keypoints.tolist() if self.keypoints is not None else [],
            "confidence": self.confidence,
            "age": self.age,
            "created_at": self.created_at
        }

class TrackingEngine:
    def __init__(self, max_age=30, match_threshold=0.4):
        self.active_tracks = {}
        self.max_age = max_age
        self.match_threshold = match_threshold
    
    def match_keypoints(self, kpts1, kpts2):
        if kpts1 is None or kpts2 is None or len(kpts1) == 0 or len(kpts2) == 0:
            return 1.0
        
        try:
            v1 = kpts1.flatten()
            v2 = kpts2.flatten()
            
            if len(v1) == 0 or len(v2) == 0:
                return 1.0
            
            v1 = v1 / (np.linalg.norm(v1) + 1e-6)
            v2 = v2 / (np.linalg.norm(v2) + 1e-6)
            return cosine(v1, v2)
        except:
            return 1.0
    
    def update(self, objects):
        persons = []
        for obj in objects:
            if obj.get("type") == "person" and obj.get("keypoints"):
                kpts = obj.get("keypoints")
                if isinstance(kpts, list) and len(kpts) > 0:
                    try:
                        kpts_array = np.array(kpts)
                        if kpts_array.size > 0:
                            persons.append({
                                "keypoints": kpts_array,
                                "confidence": float(obj.get("confidence", 0))
                            })
                    except:
                        continue
        
        matched_ids = set()
        updated_tracks = []
        
        for person in persons:
            kpts = person["keypoints"]
            conf = person["confidence"]
            
            best_track_id = None
            best_dist = float('inf')
            
            for track_id, track in self.active_tracks.items():
                if track_id in matched_ids:
                    continue
                
                dist = self.match_keypoints(kpts, track.keypoints)
                if dist < best_dist and dist < self.match_threshold:
                    best_track_id = track_id
                    best_dist = dist
            
            if best_track_id:
                track = self.active_tracks[best_track_id]
                track.keypoints = kpts
                track.confidence = conf
                track.last_seen = time.time()
                track.age += 1
                track.update_position_history()
                matched_ids.add(best_track_id)
                updated_tracks.append(track)
            else:
                track = Track(kpts, conf)
                track.update_position_history()
                self.active_tracks[track.id] = track
                updated_tracks.append(track)
        
        expired = [tid for tid, t in self.active_tracks.items() if t.is_expired(self.max_age)]
        for tid in expired:
            del self.active_tracks[tid]
        
        return updated_tracks
