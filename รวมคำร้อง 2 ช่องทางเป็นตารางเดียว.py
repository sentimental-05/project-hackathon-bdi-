"""
unify_complaints.py
===================================================================
แกนของ "ทาง B" : รวมคำร้อง 2 ช่องทางเป็นตารางเดียว
  - ช่องทางคน  : ข้อมูลคำร้องเทศบาล (CSV)
  - ช่องทาง AI : คำร้องจราจรจาก YOLO (complaints_ai.csv จาก complaint_logger)

ผลลัพธ์: unified_complaints.csv  (schema เดียวกันทั้งหมด)
===================================================================
"""
import pandas as pd
from complaint_logger import UNIFIED_FIELDS

CITIZEN_CSV = "ข_อม_ลคำร_อง_sampled.csv"
AI_CSV = "complaints_ai.csv"
OUT_CSV = "unified_complaints.csv"


def be_to_iso(date_str):
    """แปลงวันที่ไทย DD/MM/พ.ศ. -> ISO YYYY-MM-DD (ปี ค.ศ. = พ.ศ.-543)"""
    if not isinstance(date_str, str) or "/" not in date_str:
        return ""
    try:
        d, m, y = date_str.strip().split("/")
        y = int(y)
        if y > 2400:           # เป็นปี พ.ศ.
            y -= 543
        return f"{y:04d}-{int(m):02d}-{int(d):02d}"
    except Exception:
        return ""


def load_citizen(path):
    """แปลงคำร้องเทศบาล -> schema กลาง (source = citizen)"""
    df = pd.read_csv(path)
    out = pd.DataFrame()
    out["complaint_id"] = "CIT-" + df["เลขคำร้อง"].astype(str)
    out["source"] = "citizen"
    out["category"] = df["ประเภทคำร้อง"]
    out["subject"] = df["เรื่องร้องทุกข์"]
    out["department"] = df["ส่วนงาน"].fillna("") + " / " + df["ฝ่าย"].fillna("")
    out["zone"] = df["เขต"]
    out["community"] = df["ชุมชน"]
    out["lat"] = ""                       # คำร้องคนไม่มีพิกัด
    out["lon"] = ""
    out["received_date"] = df["วันที่รับเรื่อง"].apply(be_to_iso)
    out["done_date"] = df["วันที่เสร็จ"].apply(be_to_iso)
    out["status"] = df["สถานะ"]
    out["vehicle_type"] = ""
    out["confidence"] = ""
    out["camera_id"] = ""
    out["evidence_path"] = ""
    return out[UNIFIED_FIELDS]


def load_ai(path):
    """คำร้อง AI อยู่ใน schema กลางอยู่แล้ว"""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"  [ข้าม] ไม่พบ {path} (ยังไม่มีคำร้องจาก AI)")
        return pd.DataFrame(columns=UNIFIED_FIELDS)
    for col in UNIFIED_FIELDS:
        if col not in df.columns:
            df[col] = ""
    return df[UNIFIED_FIELDS]


def main():
    print("=" * 55)
    print(" รวมคำร้อง 2 ช่องทาง -> ตารางเดียว (ทาง B)")
    print("=" * 55)

    citizen = load_citizen(CITIZEN_CSV)
    ai = load_ai(AI_CSV)
    unified = pd.concat([citizen, ai], ignore_index=True)

    print(f"  คำร้องจากประชาชน : {len(citizen):>4} รายการ")
    print(f"  คำร้องจาก AI      : {len(ai):>4} รายการ")
    print(f"  รวมทั้งหมด        : {len(unified):>4} รายการ")
    print()
    print("  สัดส่วนตามช่องทาง:")
    print(unified["source"].value_counts().to_string())
    print()
    print("  ประเภทคำร้อง 8 อันดับแรก:")
    print(unified["category"].value_counts().head(8).to_string())

    unified.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n  บันทึกตารางรวมที่ {OUT_CSV}")
    print("\n  ตัวอย่างคำร้อง AI ในตารางรวม:")
    print(unified[unified["source"] == "ai_detection"]
          [["complaint_id", "category", "zone", "status", "vehicle_type"]]
          .head().to_string(index=False))


if __name__ == "__main__":
    main()
