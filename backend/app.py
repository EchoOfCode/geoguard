from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
import json, asyncio, time
from contextlib import asynccontextmanager
from tracking import TrackingEngine
from prediction import PredictionEngine
from db import Database
import os
import base64
import time
from fastapi import FastAPI, WebSocket, Request


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Backend LIVE @ http://127.0.0.1:8000")
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


tracker = TrackingEngine()
predictor = PredictionEngine()
db = Database()
clients = set()


@app.get("/health")
async def health(): return {"status": "ok"}


@app.post("/ingest")
async def ingest(packet: dict):
    tracks = tracker.update(packet.get("objects", []))
    alerts = predictor.predict(tracks)
    db.insert_packet(packet)
    if alerts: db.insert_alerts(alerts)
   
    data = {"tracks": [t.to_dict() for t in tracks], "alerts": alerts}
    for c in list(clients):
        try: await c.send_json(data)
        except: clients.discard(c)
    return {"status": "ok", "tracks": len(tracks)}


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    clients.add(websocket)
    try:
        while True: await websocket.receive_text()
    finally: clients.discard(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)