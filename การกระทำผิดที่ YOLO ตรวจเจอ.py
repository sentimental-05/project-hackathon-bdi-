"""
complaint_logger.py
===================================================================
โมดูลแปลง "การกระทำผิดที่ YOLO ตรวจเจอ" -> "คำร้องจราจร" 1 record
ใช้ฟอร์แมตเดียวกับคำร้องเทศบาล เพื่อให้รวมเป็นตารางเดียวได้ (ทาง B)

วิธีใช้ใน main.py (ดูไฟล์ snippet ที่ให้ไว้):
    from complaint_logger import ComplaintLogger
    self.complaint = ComplaintLogger(camera_title=self.worker.title)
    ...
    self.complaint.file(violation="wrong_way", camera_id=..., vehicle_type=cls_name,
                        confidence=conf, frame=frame, bbox=(x1,y1,x2,y2))
===================================================================
"""
import os
import csv
import json
from datetime import datetime

# ---- schema กลางที่ทั้ง 2 ช่องทาง (คน + AI) ใช้ร่วมกัน ----
UNIFIED_FIELDS = [
    "complaint_id", "source", "category", "subject", "department",
    "zone", "community", "lat", "lon",
    "received_date", "done_date", "status",
    "vehicle_type", "confidence", "camera_id", "evidence_path",
]

# ---- แปลงชนิดการกระทำผิด -> ข้อมูลคำร้อง ----
VIOLATION_MAP = {
    "wrong_way": {
        "category": "ขับขี่ย้อนศร",
        "subject": "ตรวจพบยานพาหนะขับขี่ย้อนศร",
        "department": "สำนักการจราจรและขนส่ง",
    },
    "no_helmet": {
        "category": "ไม่สวมหมวกนิรภัย",
        "subject": "ตรวจพบผู้ขับขี่รถจักรยานยนต์ไม่สวมหมวกกันน็อก",
        "department": "สำนักการจราจรและขนส่ง",
    },
}


class ComplaintLogger:
    """สร้างคำร้องจราจรอัตโนมัติ 1 record ต่อการกระทำผิด 1 ครั้ง"""

    def __init__(self,
                 camera_title: str = "unknown",
                 out_csv: str = "complaints_ai.csv",
                 camera_config: str = "camera_locations.json",
                 evidence_dir: str = "evidence"):
        self.camera_title = camera_title
        self.out_csv = out_csv
        self.evidence_dir = evidence_dir
        self._seq = 0
        self._year_be = datetime.now().year + 543      # ปี พ.ศ. ใช้ทำเลขคำร้อง

        # โหลดพิกัด/เขต ของแต่ละกล้องจาก config (ถ้ามี)
        self.cam_loc = {}
        if os.path.exists(camera_config):
            with open(camera_config, encoding="utf-8") as f:
                self.cam_loc = json.load(f)

        # เขียน header ถ้าไฟล์ยังไม่มี
        if not os.path.exists(out_csv):
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(UNIFIED_FIELDS)

    # ---------------------------------------------------------------
    def _save_evidence(self, frame, bbox, complaint_id):
        """ครอปภาพหลักฐานจากเฟรม -> คืน path (ถ้าทำไม่ได้คืน '')"""
        if frame is None or bbox is None:
            return ""
        try:
            import cv2
            os.makedirs(self.evidence_dir, exist_ok=True)
            x1, y1, x2, y2 = [int(v) for v in bbox]
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            path = os.path.join(self.evidence_dir, f"{complaint_id.replace('/', '_')}.jpg")
            cv2.imwrite(path, crop)
            return path
        except Exception:
            return ""

    # ---------------------------------------------------------------
    def file(self, violation: str, camera_id, vehicle_type: str = "",
             confidence: float = None, frame=None, bbox=None) -> dict:
        """
        ยื่นคำร้องจราจร 1 รายการ
        violation: 'wrong_way' หรือ 'no_helmet'
        คืน dict ของ record ที่บันทึก (เผื่ออยากใช้ต่อ)
        """
        info = VIOLATION_MAP.get(violation, {
            "category": violation, "subject": f"ตรวจพบ {violation}",
            "department": "สำนักการจราจรและขนส่ง"})

        self._seq += 1
        complaint_id = f"AI-{self._year_be % 100:02d}/{self._seq:05d}"

        loc = self.cam_loc.get(str(camera_id)) or self.cam_loc.get(self.camera_title) or {}
        evidence = self._save_evidence(frame, bbox, complaint_id)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        record = {
            "complaint_id": complaint_id,
            "source": "ai_detection",
            "category": info["category"],
            "subject": info["subject"],
            "department": info["department"],
            "zone": loc.get("zone", "ไม่ระบุ"),
            "community": loc.get("community", ""),
            "lat": loc.get("lat", ""),
            "lon": loc.get("lon", ""),
            "received_date": now,
            "done_date": "",                 # ยังไม่ดำเนินการ
            "status": "รอตรวจสอบ",
            "vehicle_type": vehicle_type,
            "confidence": round(confidence, 3) if confidence is not None else "",
            "camera_id": camera_id,
            "evidence_path": evidence,
        }

        with open(self.out_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([record[k] for k in UNIFIED_FIELDS])
        return record


# ---- ทดสอบ standalone: สร้างคำร้อง AI ตัวอย่างไว้ดูฟอร์แมต ----
if __name__ == "__main__":
    logger = ComplaintLogger(camera_title="แยกประตูเมือง", out_csv="complaints_ai.csv")
    logger.file("wrong_way", camera_id="CAM_01", vehicle_type="motorcycle", confidence=0.91)
    logger.file("no_helmet", camera_id="CAM_01", vehicle_type="motorcycle", confidence=0.78)
    logger.file("wrong_way", camera_id="CAM_02", vehicle_type="car", confidence=0.85)
    print("สร้าง complaints_ai.csv ตัวอย่างแล้ว")
