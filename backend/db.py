import sqlite3
import json
from datetime import datetime, timedelta
import os

class Database:
    def __init__(self, db_path="data/geoguard.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.init_db()
    
    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_db(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS packets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT,
                timestamp REAL,
                scene_type TEXT,
                frame_rate INTEGER,
                objects_json TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_type TEXT,
                track_id TEXT,
                confidence REAL,
                timestamp REAL,
                message TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        conn.commit()
        conn.close()
        print("✓ Database initialized")
    
    def insert_packet(self, packet_dict):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO packets (camera_id, timestamp, scene_type, frame_rate, objects_json)
            VALUES (?, ?, ?, ?, ?)
        """, (
            packet_dict.get("camera_id"),
            packet_dict.get("timestamp"),
            packet_dict.get("scene_type"),
            packet_dict.get("frame_rate"),
            json.dumps(packet_dict.get("objects", []))
        ))
        
        conn.commit()
        conn.close()
    
    def insert_alerts(self, alerts):
        if not alerts:
            return
        
        conn = self.get_connection()
        cursor = conn.cursor()
        
        for alert in alerts:
            cursor.execute("""
                INSERT INTO alerts (alert_type, track_id, confidence, timestamp, message)
                VALUES (?, ?, ?, ?, ?)
            """, (
                alert.get("type"),
                alert.get("track_id"),
                alert.get("confidence"),
                alert.get("timestamp"),
                alert.get("message", "")
            ))
        
        conn.commit()
        conn.close()
    
    def get_recent_alerts(self, limit=20):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT alert_type, track_id, confidence, timestamp, message
            FROM alerts
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def get_metrics(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT COUNT(*) as count FROM packets
            WHERE created_at > datetime('now', '-10 seconds')
        """)
        recent_packets = cursor.fetchone()["count"]
        
        cursor.execute("""
            SELECT COUNT(*) as count FROM alerts
            WHERE created_at > datetime('now', '-30 seconds')
        """)
        recent_alerts = cursor.fetchone()["count"]
        
        conn.close()
        
        return {
            "recent_packets": recent_packets,
            "recent_alerts": recent_alerts,
            "fps": recent_packets / 10 if recent_packets > 0 else 0
        }
