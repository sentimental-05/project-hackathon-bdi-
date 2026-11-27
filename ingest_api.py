# -*- coding: utf-8 -*-
"""
ingest_api.py — บริการรับข้อมูลจากกล้องแบบ real-time
รัน:  uvicorn ingest_api:app --reload --port 8000

ออกแบบ endpoint:
  POST /event   รับ event ราย vehicle ที่กล้องตรวจจับได้
  GET  /status  ดูสถานะโมเดล (จำนวนหน้าต่างที่เรียน, MAE)
  GET  /forecast  ทายปริมาณรถ/ย้อนศรของหน้าต่างถัดไป

แนวคิด: สะสม event ลงหน้าต่าง 5 นาที พอข้ามไปหน้าต่างใหม่
        = หน้าต่างเก่าปิดสมบูรณ์ → ป้อนค่าจริงให้โมเดลเรียน (observe)
"""
from __future__ import annotations
import csv
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from online_forecaster import OnlineForecaster

WINDOW_MIN = 5
EVENTS_CSV = Path("events.csv")

app = FastAPI(title="Traffic Ingest – ศรีฐาน")
model = OnlineForecaster.load()

# บัฟเฟอร์หน้าต่างปัจจุบัน
_cur_window = None                  # datetime ที่ floor แล้ว
_counts = {"IN": 0, "OUT": 0, "WRONGWAY": 0}


class Event(BaseModel):
    timestamp: str                  # ISO 8601 เช่น "2026-05-31T17:25:03"
    direction: str                  # IN / OUT / WRONGWAY
    vehicle_class: str = "car"      # car / truck / motorcycle


def _floor(ts: datetime) -> datetime:
    return ts.replace(minute=(ts.minute // WINDOW_MIN) * WINDOW_MIN,
                      second=0, microsecond=0)


def _close_window(w: datetime):
    """ปิดหน้าต่างที่ครบ → ให้โมเดลเรียนจากค่าจริง แล้วเซฟ"""
    total = sum(_counts.values())
    model.observe(hour=w.hour, minute=w.minute, dow=w.weekday(),
                  total=total, wrongway=_counts["WRONGWAY"])
    model.save()


def _append_log(ev: Event):
    new = not EVENTS_CSV.exists()
    with open(EVENTS_CSV, "a", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        if new:
            wtr.writerow(["timestamp", "direction", "class"])
        wtr.writerow([ev.timestamp, ev.direction, ev.vehicle_class])


@app.post("/event")
def ingest(ev: Event):
    global _cur_window, _counts
    ts = datetime.fromisoformat(ev.timestamp)
    w = _floor(ts)

    if _cur_window is None:
        _cur_window = w
    elif w > _cur_window:                 # ข้ามหน้าต่าง → ปิดอันเก่า
        _close_window(_cur_window)
        _counts = {"IN": 0, "OUT": 0, "WRONGWAY": 0}
        _cur_window = w

    d = ev.direction.upper()
    if d in _counts:
        _counts[d] += 1
    _append_log(ev)
    return {"ok": True, "window": _cur_window.isoformat(), "counts": _counts}


@app.get("/violations/latest")
def forecast():
    """ทายหน้าต่างถัดไปจากเวลา ณ ตอนนี้"""
    now = datetime.now()
    pred = model.predict(hour=now.hour, minute=now.minute, dow=now.weekday())
    return {"predict_next_window": {k: round(v, 1) for k, v in pred.items()}}


@app.get("/status")
def status():
    return model.report()
