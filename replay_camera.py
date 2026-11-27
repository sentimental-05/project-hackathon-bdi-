# -*- coding: utf-8 -*-
"""
replay_camera.py — จำลองกล้องส่งข้อมูลสดเข้า API
ใช้ไฟล์นับรถจริงเป็นแหล่ง แล้วยิงทีละ event เข้า POST /event

รัน (ต้องเปิด ingest_api ไว้ก่อน):
    python replay_camera.py counts_ย้อนศร.csv --speed 50

--speed = เร่งเวลากี่เท่า (50 = เร็วกว่าจริง 50 เท่า, 0 = ไม่หน่วง ยิงรัว)
"""
import argparse
import time
import requests
import pandas as pd

API = "http://localhost:8000/event"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--speed", type=float, default=0.0)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, parse_dates=["timestamp"]).sort_values("timestamp")

    # ขยาย delta เป็น event รายคัน (delta=3 → ยิง 3 ครั้ง)
    prev_ts = None
    sent = 0
    for _, row in df.iterrows():
        n = int(row.get("delta", 1)) or 1
        if args.speed and prev_ts is not None:
            gap = (row["timestamp"] - prev_ts).total_seconds() / args.speed
            if gap > 0:
                time.sleep(min(gap, 5))     # หน่วงตามเวลาจริง (เพดาน 5 วิ)
        for _ in range(n):
            payload = {
                "timestamp": row["timestamp"].isoformat(),
                "direction": str(row["direction"]),
                "vehicle_class": str(row.get("class", "car")),
            }
            try:
                requests.post(API, json=payload, timeout=3)
                sent += 1
            except Exception as e:
                print("ส่งไม่สำเร็จ:", e)
        prev_ts = row["timestamp"]
    print(f"ส่ง event ทั้งหมด {sent} รายการเสร็จสิ้น")


if __name__ == "__main__":
    main()
