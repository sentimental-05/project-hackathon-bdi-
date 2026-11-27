# -*- coding: utf-8 -*-
"""
online_forecaster.py
โมเดลพยากรณ์แบบ online — เทรนต่อเนื่องทีละหน้าต่างเวลา
เป้าหมายตอนนี้: ทำนาย 'ปริมาณรถรวม' และ 'จำนวนย้อนศร' ของหน้าต่างถัดไป
(งานที่เวลาเฉลยคำตอบให้เอง จึง self-train ได้จริงโดยไม่ต้องมี label จากคน)

ใช้ร่วมกับ ingest_api.py — แต่เทสต์เดี่ยว ๆ ก็ได้ด้วย replay_camera.py
"""
from __future__ import annotations
import pickle
from pathlib import Path
from river import linear_model, preprocessing, compose, metrics

STATE_PATH = Path("model_state.pkl")


def _new_pipeline():
    """สเกล feature + linear regression (อัปเดตได้ทีละตัวอย่าง)"""
    return compose.Pipeline(
        preprocessing.StandardScaler(),
        linear_model.LinearRegression(),
    )


class OnlineForecaster:
    """
    หนึ่ง instance ดูแลหลายเป้าหมาย (total, wrongway)
    แต่ละเป้าหมายมีโมเดล + ตัววัด MAE ของตัวเอง
    ใช้ค่า lag (หน้าต่างก่อนหน้า) + เวลาในวันเป็น feature
    """

    TARGETS = ("total", "wrongway")

    def __init__(self):
        self.models = {t: _new_pipeline() for t in self.TARGETS}
        self.mae = {t: metrics.MAE() for t in self.TARGETS}
        self.prev = {t: None for t in self.TARGETS}   # ค่าจริงของหน้าต่างก่อน
        self.n_seen = 0

    # ---- สร้าง feature จากเวลา + lag ----
    def _features(self, hour: int, minute: int, dow: int) -> dict:
        return {
            "hour": hour,
            "minute": minute,
            "dow": dow,                       # วันในสัปดาห์ 0=จันทร์
            "lag_total": self.prev["total"] or 0,
            "lag_wrongway": self.prev["wrongway"] or 0,
        }

    def predict(self, hour: int, minute: int, dow: int) -> dict:
        """ทายค่าหน้าต่างถัดไป (เรียกก่อน observe)"""
        x = self._features(hour, minute, dow)
        return {t: max(0.0, self.models[t].predict_one(x)) for t in self.TARGETS}

    def observe(self, hour: int, minute: int, dow: int, total: float, wrongway: float):
        """
        ป้อนค่าจริงของหน้าต่างที่เพิ่งปิด → test-then-train:
        ถ้าเคยทายไว้ก่อนหน้า ให้เก็บ error แล้วค่อยเรียน
        """
        x = self._features(hour, minute, dow)
        truth = {"total": float(total), "wrongway": float(wrongway)}
        for t in self.TARGETS:
            if self.n_seen > 0:                      # มี lag แล้วถึงประเมิน
                yp = max(0.0, self.models[t].predict_one(x))
                self.mae[t].update(truth[t], yp)
            self.models[t].learn_one(x, truth[t])    # เรียนต่อเนื่อง
            self.prev[t] = truth[t]
        self.n_seen += 1

    def report(self) -> dict:
        return {
            "n_windows_seen": self.n_seen,
            "mae_total": round(self.mae["total"].get(), 2),
            "mae_wrongway": round(self.mae["wrongway"].get(), 3),
        }

    # ---- persistence: โหลด/บันทึกสถานะ เพื่อให้เทรนต่อข้ามการรีสตาร์ท ----
    def save(self, path: Path = STATE_PATH):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path = STATE_PATH) -> "OnlineForecaster":
        if Path(path).exists():
            with open(path, "rb") as f:
                return pickle.load(f)
        return cls()
