"""
Vehicle Counter  v6
====================
แก้ไขจาก v4:
  - กำหนด counting line / divider เองได้ทั้ง CLI และ JSON config
  - calibration click พิกัดถูกต้องเสมอ (รองรับ resize หน้าต่าง)
  - บันทึก/โหลด calibration อัตโนมัติ (cameras.json)
  - ตรวจจับรถย้อนศร (กล่องแดง + ข้อความ)
  - เพิ่ม motorcycle (class 3)
  - ตรวจสอบหมวกกันน็อก (ต้องใช้ --helmet-model)

ใช้งาน:
    # ง่ายสุด (กำหนดเส้นทีหลังด้วย c)
    python vehicle_counter.py --urls "URL"

    # กำหนดเส้นตรงจาก CLI (เส้นเดียวกันทุกกล้อง)
    python vehicle_counter.py --urls "URL" \
        --count-line "0,700,1920,700" \
        --div-line "960,0,960,1080"

    # กำหนดแยกรายกล้องด้วย JSON
    python vehicle_counter.py --urls "URL1" "URL2" --config cameras.json

    # พร้อม helmet model
    python vehicle_counter.py --urls "URL" --helmet-model helmet.pt

รูปแบบ cameras.json:
    {
      "ชื่อคลิป": {
        "count_line": [[x1,y1],[x2,y2]],
        "div_line":   [[x3,y3],[x4,y4]]
      }
    }
    (บันทึกอัตโนมัติเมื่อ calibrate ด้วย c)

Keys:
    q / ESC  — หยุดทุกกล้อง
    Tab      — สลับกล้อง active (กรอบส้ม)
    c        — calibration mode (click 4 จุดในหน้าต่างนั้น)
    r        — reset count
    s        — snapshot
    + / =    — เร่งความเร็ว
    -        — ลดความเร็ว
    d / →    — กรอหน้า 10 วิ (MP4)
    a / ←    — กรอหลัง 10 วิ (MP4)
"""

import cv2
import csv
import json
import os
import time
import math
import queue
import threading
import argparse
import subprocess
import re
import numpy as np
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO

# ════════════════════════════ CONFIG ══════════════════════════
DEVICE              = 'cpu'
MODEL_PATH          = 'yolo12l.pt'
DISPLAY_RATIO       = 0.5
LOG_INTERVAL_SEC    = 30
TRACK_CLASSES       = [2, 3, 7]     # car, motorcycle, truck (COCO)
COUNTING_LINE_RATIO = 0.65
SEEK_SECONDS        = 10
SPEED_STEPS         = [0.25, 0.5, 1.0, 2.0, 4.0]
FRAME_QUEUE_SIZE    = 2
REID_IOU_THRESH     = 0.35
REID_HIST_BINS      = 32
REID_HIST_THRESH    = 0.75
REID_MAX_AGE_SEC    = 5.0
KEY_LEFT            = 2424832
KEY_RIGHT           = 2555904
CAM_CONFIG_FILE     = 'cameras.json'   # บันทึก calibration ไว้ที่นี่
WRONGWAY_FRAMES     = 3                # ต้องข้ามในทิศตรงข้ามติดกัน N frame


# ════════════════════════════ UTILITIES ═══════════════════════

def sanitize(s: str) -> str:
    return re.sub(r'[^\w]', '_', s)[-60:]

def is_local(path: str) -> bool:
    return not path.startswith('http')

def is_playlist(url: str) -> bool:
    return 'list=' in url and 'watch?v=' not in url

def get_title(url: str) -> str:
    if is_local(url):
        base = url.replace('\\', '/').split('/')[-1]
        return sanitize(base.rsplit('.', 1)[0]) or 'local'
    try:
        r = subprocess.run(['yt-dlp', '--no-warnings', '--get-title', url],
                           capture_output=True, text=True, timeout=20)
        t = r.stdout.strip().split('\n')[0]
        if t:
            return sanitize(t)
    except Exception:
        pass
    return sanitize(url)

def expand_playlist(url: str) -> list[tuple[str, str]]:
    print(f"[INFO] ดึง playlist: {url}")
    try:
        r = subprocess.run(
            ['yt-dlp', '--no-warnings', '--flat-playlist',
             '--print', '%(url)s|||%(title)s', url],
            capture_output=True, text=True, timeout=60)
        out = []
        for line in r.stdout.strip().splitlines():
            if '|||' not in line:
                continue
            vid, title = line.split('|||', 1)
            vid = vid.strip()
            if not vid.startswith('http'):
                vid = f"https://www.youtube.com/watch?v={vid}"
            out.append((vid, sanitize(title.strip()) or sanitize(vid)))
        print(f"[INFO] พบ {len(out)} คลิป")
        return out
    except Exception as e:
        print(f"[ERROR] expand_playlist: {e}")
        return []

def get_stream_url(url: str) -> str | None:
    try:
        r = subprocess.run(
            ['yt-dlp', '--no-warnings', '-f', 'best[ext=mp4]/best', '--get-url', url],
            capture_output=True, text=True, timeout=30)
        s = r.stdout.strip().split('\n')[0]
        if s:
            return s
        print(f"[ERROR] yt-dlp: {r.stderr[:200]}")
    except Exception as e:
        print(f"[ERROR] yt-dlp: {e}")
    return None

def grid_positions(n: int, ww: int, wh: int, mg: int = 8) -> list[tuple[int, int]]:
    cols = math.ceil(math.sqrt(n))
    return [((i % cols) * (ww + mg), (i // cols) * (wh + mg)) for i in range(n)]

# ── config file helpers ────────────────────────────────────────

def load_cam_config() -> dict:
    if os.path.exists(CAM_CONFIG_FILE):
        try:
            with open(CAM_CONFIG_FILE, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def save_cam_config(title: str, count_p1, count_p2, div_p1, div_p2):
    cfg = load_cam_config()
    cfg[title] = {
        'count_line': [list(count_p1), list(count_p2)],
        'div_line':   [list(div_p1),   list(div_p2)]
    }
    with open(CAM_CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"[CONFIG] บันทึก calibration → {CAM_CONFIG_FILE}")

def parse_line_arg(s: str) -> tuple[tuple[int,int], tuple[int,int]] | None:
    """'x1,y1,x2,y2' → ((x1,y1),(x2,y2))"""
    if not s:
        return None
    try:
        x1,y1,x2,y2 = map(int, s.split(','))
        return (x1,y1), (x2,y2)
    except Exception:
        print(f"[WARN] parse_line_arg ผิดรูปแบบ: '{s}'  ต้องเป็น x1,y1,x2,y2")
        return None


# ════════════════════════════ REID ════════════════════════════

class ReIDManager:
    def __init__(self):
        self._store: dict[str, list] = {'IN': [], 'OUT': []}
        self._lock = threading.Lock()

    @staticmethod
    def _hist(frame: np.ndarray, box: tuple) -> np.ndarray:
        x1,y1,x2,y2 = [max(0,v) for v in box[:4]]
        x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
        if x2<=x1 or y2<=y1:
            return np.zeros(REID_HIST_BINS*3, np.float32)
        crop = frame[y1:y2, x1:x2]
        h = np.concatenate([
            cv2.calcHist([crop],[c],None,[REID_HIST_BINS],[0,256]).flatten()
            for c in range(3)
        ]).astype(np.float32)
        n = np.linalg.norm(h)
        return h/n if n>0 else h

    @staticmethod
    def _iou(a,b):
        ix1,iy1 = max(a[0],b[0]),max(a[1],b[1])
        ix2,iy2 = min(a[2],b[2]),min(a[3],b[3])
        inter = max(0,ix2-ix1)*max(0,iy2-iy1)
        if not inter: return 0.0
        return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

    def is_duplicate(self, frame, box, d):
        h=self._hist(frame,box); now=time.time()
        with self._lock:
            self._store[d]=[e for e in self._store[d] if now-e[2]<REID_MAX_AGE_SEC]
            for ph,pb,_ in self._store[d]:
                if float(np.dot(h,ph))>=REID_HIST_THRESH or self._iou(box,pb)>=REID_IOU_THRESH:
                    return True
        return False

    def register(self, frame, box, d):
        h=self._hist(frame,box)
        with self._lock: self._store[d].append((h,box,time.time()))


# ════════════════════════════ HELMET DETECTOR ═════════════════

class HelmetDetector:
    """
    ตรวจหมวกกันน็อกบนผู้ขับมอเตอร์ไซต์
    ต้องการ YOLO model ที่ train บน helmet dataset
    (เช่น จาก Roboflow: motorcycle-helmet-detection)
    class ที่ต้องมีในmodel: 'helmet' หรือ 'with_helmet'
                             'no_helmet' หรือ 'without_helmet'
    """
    def __init__(self, model_path: str | None):
        self.model   = YOLO(model_path) if model_path else None
        self.enabled = model_path is not None
        if self.enabled:
            print(f"[INFO] Helmet model โหลดแล้ว: {model_path}")

    def check(self, frame: np.ndarray, box: tuple) -> str:
        """
        คืน: 'HELMET', 'NO HELMET', หรือ '?' ถ้าไม่มี model
        """
        if not self.enabled:
            return '?'
        x1,y1,x2,y2 = box
        # crop บริเวณศีรษะ = ส่วนบน 45% ของ bounding box
        head_y2 = y1 + int((y2-y1)*0.45)
        crop = frame[max(0,y1):head_y2, max(0,x1):min(frame.shape[1],x2)]
        if crop.size == 0:
            return '?'
        try:
            results = self.model.predict(crop, verbose=False, imgsz=128)
            if results[0].boxes:
                for cidx in results[0].boxes.cls.int().cpu().tolist():
                    cls = self.model.names[cidx].lower()
                    if any(k in cls for k in ('helmet','with')):
                        return 'HELMET'
                    if any(k in cls for k in ('no_helmet','no-helmet','without','bare')):
                        return 'NO HELMET'
        except Exception:
            pass
        return 'NO HELMET'   # ถ้าตรวจหัวแล้วไม่เจอหมวก = ไม่ใส่


# ════════════════════════════ CALIBRATOR ══════════════════════

class LaneCalibrator:
    """
    กด c → click 4 จุดในหน้าต่างนั้น:
      จุด 1+2 = counting line  (ตามแนวถนน)
      จุด 3+4 = lane divider   (แบ่ง IN/OUT)
    พิกัด mapping ถูกต้องเสมอแม้หน้าต่างถูก resize
    """
    def __init__(self, h: int, w: int,
                 count_p1=None, count_p2=None,
                 div_p1=None,   div_p2=None):
        self.h, self.w         = h, w
        self.calibration_mode  = False
        self.pts: list[tuple[int,int]] = []
        self.win_name          = ''   # set ก่อนใช้
        mid_y = int(h * COUNTING_LINE_RATIO)
        self.count_p1 = count_p1 or (0,    mid_y)
        self.count_p2 = count_p2 or (w,    mid_y)
        self.div_p1   = div_p1   or (w//2, 0)
        self.div_p2   = div_p2   or (w//2, h)

    @staticmethod
    def _cross(ax,ay,bx,by,px,py):
        return (bx-ax)*(py-ay)-(by-ay)*(px-ax)

    def is_below(self, px, py) -> bool:
        return self._cross(*self.count_p1, *self.count_p2, px, py) >= 0

    def is_right(self, px, py) -> bool:
        # เช็กว่าจุดที่ 3 อยู่สูงกว่าจุดที่ 4 หรือไม่ เพื่อปรับทิศทาง Cross Product อัตโนมัติ
        if self.div_p1[1] < self.div_p2[1]:
            return self._cross(*self.div_p1, *self.div_p2, px, py) <= 0
        else:
            return self._cross(*self.div_p2, *self.div_p1, px, py) <= 0

    def mouse_callback(self, event, x, y, flags, param):
        """
        แปลงพิกัด click → พิกัดของ frame ต้นฉบับ
        รองรับหน้าต่างที่ถูก resize แล้ว
        """
        if not self.calibration_mode or event != cv2.EVENT_LBUTTONDOWN:
            return
        # ดึงขนาดจริงของ image area ในหน้าต่าง (รองรับ resize)
        ox, oy = self._map_coords(x, y)
        self.pts.append((ox, oy))
        n = len(self.pts)
        print(f"[CAL] จุด {n}: ({ox},{oy})")
        if n == 2:
            self.count_p1, self.count_p2 = self.pts[0], self.pts[1]
            print(f"[CAL] Counting line: {self.count_p1}→{self.count_p2}")
        elif n == 4:
            self.div_p1, self.div_p2 = self.pts[2], self.pts[3]
            print(f"[CAL] Divider: {self.div_p1}→{self.div_p2}")
            self.pts.clear()
            self.calibration_mode = False
            print("[CAL] เสร็จ! กด r เพื่อ reset count")

    def _map_coords(self, wx: int, wy: int) -> tuple[int, int]:
        """แปลง window pixel → frame pixel (รองรับ resize)"""
        if self.win_name:
            try:
                rect = cv2.getWindowImageRect(self.win_name)
                ww, wh = rect[2], rect[3]
                if ww > 0 and wh > 0:
                    return int(wx * self.w / ww), int(wy * self.h / wh)
            except Exception:
                pass
        # fallback
        return int(wx / DISPLAY_RATIO), int(wy / DISPLAY_RATIO)

    def draw(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        cv2.line(frame, self.count_p1, self.count_p2, (0,255,255), 2)
        cv2.line(frame, self.div_p1,   self.div_p2,   (255,255,255), 2)
        dx = (self.div_p1[0]+self.div_p2[0])//2
        my = (self.count_p1[1]+self.count_p2[1])//2
        cv2.putText(frame,"OUT",(max(10,dx-90),my-8),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,0,255),2)
        cv2.putText(frame,"IN",(min(w-50,dx+8),my-8),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,255,0),2)
        for i,pt in enumerate(self.pts):
            cv2.circle(frame,pt,6,(0,165,255),-1)
            cv2.putText(frame,str(i+1),(pt[0]+8,pt[1]-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,165,255),2)
        if self.calibration_mode:
            hints=["Click 1: ต้น counting line","Click 2: ปลาย counting line",
                   "Click 3: ต้น divider","Click 4: ปลาย divider"]
            cv2.putText(frame,f"CAL > {hints[min(len(self.pts),3)]}",
                        (10,h-12),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,165,255),2)


# ════════════════════════════ CSV LOGGER ══════════════════════

class CSVLogger:
    def __init__(self, path: str):
        self.path=path
        self._li: dict[str,int]={}; self._lo: dict[str,int]={}; self._lw: dict[str,int]={}
        with open(path,'w',newline='',encoding='utf-8') as f:
            csv.writer(f).writerow(
                ['timestamp','direction','class','total','delta'])

    # เพิ่มพารามิเตอร์ cw เพื่อรับค่า wrongway_count เข้ามาบันทึก
    def log(self, ci, co, cw):
        now=datetime.now().strftime('%Y-%m-%d %H:%M:%S'); rows=[]
        for c,n in ci.items():
            rows.append([now,'IN', c,n,n-self._li.get(c,0)]); self._li[c]=n
        for c,n in co.items():
            rows.append([now,'OUT',c,n,n-self._lo.get(c,0)]); self._lo[c]=n
        # ── เพิ่มลูปนี้เพื่อบันทึกข้อมูลรถย้อนศรลง CSV ──
        for c,n in cw.items():
            rows.append([now,'WRONGWAY',c,n,n-self._lw.get(c,0)]); self._lw[c]=n
            
        if rows:
            with open(self.path,'a',newline='',encoding='utf-8') as f:
                csv.writer(f).writerows(rows)


# ════════════════════════════ CAPTURE WORKER ══════════════════

class CaptureWorker:
    def __init__(self, url: str, cam_id: int, model: YOLO, title: str):
        self.url=url; self.cam_id=cam_id; self.model=model; self.title=title
        self.is_local=is_local(url)
        self.frame_queue: queue.Queue=queue.Queue(maxsize=FRAME_QUEUE_SIZE)
        self.cmd_queue:   queue.Queue=queue.Queue()
        self.stop_event=threading.Event()
        self.fps=25.0; self.frame_size=(0,0)
        self.speed_idx=SPEED_STEPS.index(1.0)
        self._thread=None

    @property
    def speed(self): return SPEED_STEPS[self.speed_idx]

    def start(self):
        self._thread=threading.Thread(target=self._run,daemon=True)
        self._thread.start()

    def join(self):
        if self._thread: self._thread.join()

    def send(self,cmd,val=None): self.cmd_queue.put((cmd,val))
    def stop(self): self.stop_event.set(); self.send('stop')

    def _open(self):
        src=self.url if self.is_local else (get_stream_url(self.url) or '')
        cap=cv2.VideoCapture(src)
        return cap if cap.isOpened() else None

    def _put(self, frame, boxes, pos):
        if self.frame_queue.full():
            try: self.frame_queue.get_nowait()
            except queue.Empty: pass
        try: self.frame_queue.put_nowait((frame.copy(), boxes, pos))
        except queue.Full: pass

    def _run(self):
        cap=self._open()
        if cap is None:
            print(f"[Cam{self.cam_id}] เปิดไม่ได้"); self.stop_event.set(); return
        self.fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
        ret,first=cap.read()
        if not ret:
            cap.release(); self.stop_event.set(); return
        self.frame_size=first.shape[:2]; self._infer(cap,first)
        retry=0
        while not self.stop_event.is_set():
            while not self.cmd_queue.empty():
                try:
                    cmd,val=self.cmd_queue.get_nowait()
                    if cmd=='stop': self.stop_event.set()
                    elif cmd=='speed': self.speed_idx=val
                    elif cmd=='seek' and self.is_local:
                        ms=cap.get(cv2.CAP_PROP_POS_MSEC)
                        cap.set(cv2.CAP_PROP_POS_MSEC,max(0.0,ms+val*1000))
                        print(f"[Cam{self.cam_id}] seek→{max(0,ms/1000+val):.1f}s")
                except queue.Empty: break
            if self.stop_event.is_set(): break
            ret,frame=cap.read()
            if not ret:
                if self.is_local: print(f"[Cam{self.cam_id}] วิดีโอหมด"); break
                retry+=1; print(f"[Cam{self.cam_id}] ขาด({retry})...")
                cap.release(); time.sleep(3)
                new=self._open()
                if new: cap=new
                continue
            retry=0
            if self.speed>1.0:
                for _ in range(int(self.speed)-1): cap.read()
            self._infer(cap,frame)
            if self.speed<1.0:
                time.sleep((1.0/self.fps)*(1.0/self.speed-1.0))
        cap.release(); print(f"[Cam{self.cam_id}] หยุด")

    def _infer(self, cap, frame):
        results=self.model.track(
            frame,persist=True,classes=TRACK_CLASSES,
            device=DEVICE,verbose=False)
        boxes=[]
        if results[0].boxes.id is not None:
            for box,tid,cidx in zip(
                results[0].boxes.xyxy.cpu(),
                results[0].boxes.id.int().cpu().tolist(),
                results[0].boxes.cls.int().cpu().tolist()):
                boxes.append((*map(int,box),tid,self.model.names[cidx]))
        pos=cap.get(cv2.CAP_PROP_POS_MSEC)/1000 if self.is_local else None
        self._put(frame,boxes,pos)


# ════════════════════════════ CAMERA VIEW ═════════════════════

class CameraView:
    """
    ทำงานบน main thread เท่านั้น
    1 กล้อง = 1 หน้าต่าง (ไม่มี dashboard แยก)
    """
    def __init__(self, worker: CaptureWorker, win_pos: tuple[int,int],
                 helmet_detector: HelmetDetector,
                 count_line=None, div_line=None):
        self.worker   = worker
        self.win_pos  = win_pos
        self.win_name = f"Camera {worker.cam_id}"
        self.helmet   = helmet_detector

        self.calibrator: LaneCalibrator | None = None
        self.logger:     CSVLogger      | None = None
        self.reid        = ReIDManager()

        # ── counts ─────────────────────────────────────────────
        self.count_in:    dict[str,int] = defaultdict(int)
        self.count_out:   dict[str,int] = defaultdict(int)
        self.ids_in:      set[int]      = set()
        self.ids_out:     set[int]      = set()

        # ── wrong-way ──────────────────────────────────────────
        self.wrongway_count: dict[str,int] = defaultdict(int)
        self.wrongway_ids:   set[int]      = set()
        self.prev_below:     dict[int,bool] = {}   # tid → was_below prev frame
        self.wrongway_streak: dict[int,int] = {}   # tid → consecutive reverse frames

        # ── motorcycle helmet ──────────────────────────────────
        self.helmet_status: dict[int,str] = {}     # tid → 'HELMET'/'NO HELMET'/'?'
        self.moto_helmet:   int = 0
        self.moto_nohelmet: int = 0

        # ── preset calibration ─────────────────────────────────
        self._preset_count = count_line   # ((x1,y1),(x2,y2)) หรือ None
        self._preset_div   = div_line

        self.last_log    = time.time()
        self.initialized = False
        self.last_frame: np.ndarray | None = None

    # ── init window ────────────────────────────────────────────
    def _init(self, h: int, w: int):
        # โหลด calibration จาก config file
        cfg = load_cam_config().get(self.worker.title, {})

        def pts_from_cfg(key):
            v = cfg.get(key)
            if v and len(v) == 2:
                return tuple(v[0]), tuple(v[1])
            return None, None

        cp1, cp2 = pts_from_cfg('count_line')
        dp1, dp2 = pts_from_cfg('div_line')

        # CLI args มี priority สูงกว่า JSON
        if self._preset_count:
            cp1, cp2 = self._preset_count
        if self._preset_div:
            dp1, dp2 = self._preset_div

        self.calibrator = LaneCalibrator(h, w, cp1, cp2, dp1, dp2)
        self.logger     = CSVLogger(f"counts_{self.worker.title}.csv")

        dw, dh = int(w*DISPLAY_RATIO), int(h*DISPLAY_RATIO)
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_name, dw, dh)
        cv2.moveWindow(self.win_name, self.win_pos[0], self.win_pos[1])

        # ส่ง win_name ให้ calibrator เพื่อ map coords
        self.calibrator.win_name = self.win_name
        cv2.setMouseCallback(self.win_name, self.calibrator.mouse_callback)

        self.initialized = True
        print(f"[Cam{self.worker.cam_id}] หน้าต่างเปิดที่ {self.win_pos}  ({w}×{h})")
        if cp1:
            print(f"[Cam{self.worker.cam_id}] count_line={cp1}→{cp2}  div={dp1}→{dp2}")

    # ── tick (main loop) ───────────────────────────────────────
    def tick(self, is_active: bool):
        try:
            frame, boxes, pos_sec = self.worker.frame_queue.get_nowait()
        except queue.Empty:
            frame, boxes, pos_sec = None, [], None

        if frame is not None:
            if not self.initialized:
                self._init(*frame.shape[:2])
            self.last_frame = frame
        elif self.last_frame is not None:
            frame = self.last_frame.copy()
            boxes, pos_sec = [], None
        else:
            return
        if not self.initialized:
            return

        h, w = frame.shape[:2]
        cal  = self.calibrator

        # ── counting + wrong-way + helmet ──────────────────────
        for x1,y1,x2,y2,tid,cls_name in boxes:
            cx,cy  = (x1+x2)//2, (y1+y2)//2
            bbox   = (x1,y1,x2,y2)
            below  = cal.is_below(cx, cy)
            right  = cal.is_right(cx, cy)
            is_moto = 'motorcycle' in cls_name.lower()

            # ── wrong-way detection ─────────────────────────────
            # ── wrong-way detection (ปรับปรุงใหม่ ตรวจจับการข้ามเส้นแม่นยำ) ──
            prev = self.prev_below.get(tid)
            is_wrongway = tid in self.wrongway_ids
            
            if prev is not None and not is_wrongway:
                # ตรวจสอบทิศทางย้อนศรแยกตามฝั่งเลน (เส้นสีขาว)
                if right:  # ฝั่งขวา (เลน IN) -> ปกติต้องวิ่งลงล่าง (เหนือเส้นลงใต้เส้น) 
                    # ถ้ารถวิ่งจาก ล่างขึ้นบน (เดิมอยู่ใต้เส้น prev=True -> ตอนนี้อยู่เหนือเส้น below=False) = ย้อนศร
                    cross_wrong_direction = (prev and not below)
                else:      # ฝั่งซ้าย (เลน OUT) -> ปกติต้องวิ่งขึ้นบน (ใต้เส้นขึ้นเหนือเส้น)
                    # ถ้ารถวิ่งจาก บนลงล่าง (เดิมอยู่เหนือเส้น prev=False -> ตอนนี้อยู่ใต้เส้น below=True) = ย้อนศร
                    cross_wrong_direction = (not prev and below)

                if cross_wrong_direction:
                    self.wrongway_ids.add(tid)
                    self.wrongway_count[cls_name] += 1
                    print(f"[Camera {self.worker.cam_id}] ⚠ ย้อนศร! ID:{tid} {cls_name}")

            # บันทึกสถานะเฟรมนี้ไว้ใช้เทียบในเฟรมถัดไป
            self.prev_below[tid] = below

            # ── helmet check (motorcycle เท่านั้น) ───────────────
            if is_moto and tid not in self.helmet_status:
                status = self.helmet.check(frame, bbox)
                self.helmet_status[tid] = status

            # ── normal counting ─────────────────────────────────
            if below and right and tid not in self.ids_in:
                if not self.reid.is_duplicate(frame, bbox, 'IN'):
                    self.count_in[cls_name] += 1
                    self.reid.register(frame, bbox, 'IN')
                    if is_moto:
                        st = self.helmet_status.get(tid,'?')
                        if st == 'HELMET': self.moto_helmet += 1
                        elif st == 'NO HELMET': self.moto_nohelmet += 1
                self.ids_in.add(tid)

            if below and not right and tid not in self.ids_out:
                if not self.reid.is_duplicate(frame, bbox, 'OUT'):
                    self.count_out[cls_name] += 1
                    self.reid.register(frame, bbox, 'OUT')
                    if is_moto:
                        st = self.helmet_status.get(tid,'?')
                        if st == 'HELMET': self.moto_helmet += 1
                        elif st == 'NO HELMET': self.moto_nohelmet += 1
                self.ids_out.add(tid)

            # ── วาด bounding box ────────────────────────────────
            if is_wrongway:
                box_color = (0, 0, 255)          # แดง = ย้อนศร
            elif is_moto:
                box_color = (0, 215, 255)        # เหลือง = มอเตอร์ไซต์
            else:
                box_color = (0, 255, 0)          # เขียว = ปกติ

            cv2.rectangle(frame, (x1,y1), (x2,y2), box_color, 2)
            cv2.circle(frame, (cx,cy), 4, (0,0,255), -1)

            label = f"ID:{tid} {cls_name}"
            if is_wrongway:
                label = f"⚠ WRONGWAY | {label}"
                
            if is_moto and tid in self.helmet_status:
                label += f" [{self.helmet_status[tid]}]"
                
            cv2.putText(frame, label, (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1)

        # ── draw lines + HUD ───────────────────────────────────
        cal.draw(frame)
        self._hud(frame, pos_sec)

        # ── csv ────────────────────────────────────────────────
        if time.time()-self.last_log >= LOG_INTERVAL_SEC:
            self.logger.log(dict(self.count_in), dict(self.count_out), dict(self.wrongway_count))
            self.last_log = time.time()

        # ── imshow ─────────────────────────────────────────────
        dw, dh = int(w*DISPLAY_RATIO), int(h*DISPLAY_RATIO)
        scaled = cv2.resize(frame, (dw, dh))
        if is_active:
            cv2.rectangle(scaled,(0,0),(dw-1,dh-1),(0,165,255),3)
        cv2.imshow(self.win_name, scaled)

    # ── HUD ────────────────────────────────────────────────────
    def _hud(self, frame, pos_sec):
        y   = 28; spd = self.worker.speed
        seek = "d/a=กรอ  " if self.worker.is_local else ""
        cv2.putText(frame,
            f"[{self.worker.title[:16]}] Tab=สลับ  +/-=speed({spd}x)  "
            f"{seek}c=cal  r=reset  q=หยุด",
            (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1); y+=22

        if pos_sec is not None:
            mm,ss=divmod(int(pos_sec),60)
            cv2.putText(frame,f"Time:{mm:02d}:{ss:02d}",(10,y),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,200,200),1); y+=22

        # IN / OUT
        cv2.putText(frame,"IN:",(10,y),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,255,0),2); y+=24
        for cls,cnt in self.count_in.items():
            cv2.putText(frame,f"  {cls}:{cnt}",(10,y),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2); y+=22
        y+=6
        cv2.putText(frame,"OUT:",(10,y),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,0,255),2); y+=24
        for cls,cnt in self.count_out.items():
            cv2.putText(frame,f"  {cls}:{cnt}",(10,y),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2); y+=22

        # ย้อนศร
        if self.wrongway_count:
            y+=6
            cv2.putText(frame,"⚠ ย้อนศร:",(10,y),
                        cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,0,255),2); y+=24
            for cls,cnt in self.wrongway_count.items():
                cv2.putText(frame,f"  {cls}:{cnt}",(10,y),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2); y+=22

        # helmet
        if self.helmet.enabled and (self.moto_helmet+self.moto_nohelmet>0):
            y+=6
            cv2.putText(frame,f"มอเตอร์: ใส่หมวก={self.moto_helmet}  ไม่ใส่={self.moto_nohelmet}",
                        (10,y),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,215,255),2)

    # ── helpers ────────────────────────────────────────────────
    def reset(self):
        self.count_in.clear(); self.count_out.clear()
        self.ids_in.clear();   self.ids_out.clear()
        self.wrongway_count.clear(); self.wrongway_ids.clear()
        self.prev_below.clear(); self.wrongway_streak.clear()
        self.helmet_status.clear()
        self.moto_helmet=0; self.moto_nohelmet=0
        self.reid=ReIDManager()
        print(f"[Cam{self.worker.cam_id}] reset")

    def save_calibration(self):
        if self.calibrator:
            save_cam_config(
                self.worker.title,
                self.calibrator.count_p1, self.calibrator.count_p2,
                self.calibrator.div_p1,   self.calibrator.div_p2)

    def destroy(self):
        if self.logger:
            self.logger.log(dict(self.count_in), dict(self.count_out), dict(self.wrongway_count))
        try: cv2.destroyWindow(self.win_name)
        except Exception: pass


# ════════════════════════════ MAIN ════════════════════════════

def main():
    global DEVICE
    parser = argparse.ArgumentParser(description='Vehicle Counter v6')
    parser.add_argument('--urls',         nargs='+', required=False, default=[])
    parser.add_argument('--config',       default=None,
                        help='JSON config file กำหนด URL + calibration รายกล้อง')
    parser.add_argument('--model',        default=MODEL_PATH)
    parser.add_argument('--helmet-model', default=None,
                        help='YOLO model สำหรับตรวจหมวกกันน็อก (optional)')
    parser.add_argument('--device',       default=str(DEVICE))
    parser.add_argument('--count-line',   default=None,
                        help='กำหนด counting line: "x1,y1,x2,y2" (ใช้กับทุกกล้อง)')
    parser.add_argument('--div-line',     default=None,
                        help='กำหนด lane divider: "x1,y1,x2,y2" (ใช้กับทุกกล้อง)')
    args   = parser.parse_args()
    DEVICE = int(args.device) if args.device.isdigit() else args.device

    # ── parse lines ──
    global_count_line = parse_line_arg(args.count_line)
    global_div_line   = parse_line_arg(args.div_line)

    # ── รวบรวม entries (URL + title) ──
    all_entries: list[tuple[str, str, dict]] = []   # url, title, per_cam_cfg

    if args.config:
        # โหลดจาก JSON config file
        with open(args.config, encoding='utf-8') as f:
            cfg_list = json.load(f)
        if isinstance(cfg_list, list):
            for item in cfg_list:
                url   = item.get('url','')
                title = item.get('title') or get_title(url)
                all_entries.append((url, title, item))
        else:
            print("[ERROR] config ต้องเป็น list of objects"); return
    else:
        # จาก --urls
        for raw in args.urls:
            if not raw or not raw.strip():
                continue

            if not is_local(raw) and is_playlist(raw):
                expanded = expand_playlist(raw)
                for url, title in expanded:
                    all_entries.append((url, title, {}))
            else:
                all_entries.append((raw, get_title(raw), {}))

    if not all_entries:
        print("[ERROR] ไม่มี URL  ใช้ --urls หรือ --config"); return

    n = len(all_entries)
    print(f"\n[INFO] {n} กล้อง:")
    for i,(url,title,_) in enumerate(all_entries):
        print(f"  [{i:02d}] {title:<35} {url[:60]}")

    # ── โหลด model (1 ต่อกล้อง) ──
    print(f"\n[INFO] โหลด {n} YOLO model...")
    models = [YOLO(args.model) for _ in all_entries]

    # ── helmet detector ──
    helmet = HelmetDetector(args.helmet_model)

    # ── สร้าง workers ──
    workers = [
        CaptureWorker(url, i, models[i], title)
        for i,(url,title,_) in enumerate(all_entries)
    ]
    for w in workers: w.start()

    # ── รอ frame แรก ──
    print("[INFO] รอ frame แรก...")
    deadline = time.time()+20
    while time.time()<deadline:
        if any(w.frame_size!=(0,0) for w in workers): break
        time.sleep(0.1)

    # ── grid positions ──
    h0,w0=(workers[0].frame_size if workers[0].frame_size!=(0,0) else (720,1280))
    dw,dh=int(w0*DISPLAY_RATIO),int(h0*DISPLAY_RATIO)
    positions=grid_positions(n,dw,dh,mg=8)

    # ── สร้าง CameraViews ──
    views = []
    for i,(url,title,cam_cfg) in enumerate(all_entries):
        # per-cam config override
        cl = parse_line_arg(cam_cfg.get('count_line_str','')) or global_count_line
        dl = parse_line_arg(cam_cfg.get('div_line_str',''))   or global_div_line
        # หรือพิกัดตรงๆ จาก config list format
        if 'count_line' in cam_cfg and not cl:
            raw=cam_cfg['count_line']
            if len(raw)==2: cl=(tuple(raw[0]),tuple(raw[1]))
        if 'div_line' in cam_cfg and not dl:
            raw=cam_cfg['div_line']
            if len(raw)==2: dl=(tuple(raw[0]),tuple(raw[1]))
        views.append(CameraView(workers[i], positions[i], helmet, cl, dl))

    active = 0
    print(f"\n[INFO] เริ่ม  |  q/ESC=หยุด  c=calibrate  r=reset  Tab=สลับกล้อง\n")

    # ════════════════════════════════════════════════════
    #  MAIN LOOP
    # ════════════════════════════════════════════════════
    while True:
        if all(w.stop_event.is_set() for w in workers): break

        for i,view in enumerate(views):
            if not workers[i].stop_event.is_set():
                view.tick(is_active=(i==active))

        key_raw = cv2.waitKey(1)
        if key_raw==-1: continue
        key = key_raw & 0xFF

        # หยุดทั้งหมด
        if key==27 or key==ord('q'):
            print("[INFO] หยุดทั้งหมด")
            for w in workers: w.stop()
            break

        # สลับกล้อง
        elif key==ord('\t'):
            active=(active+1)%n
            print(f"[INFO] Active→Cam{active}: {workers[active].title}")

        # เลือกด้วยตัวเลข
        elif ord('0')<=key<=ord('9'):
            idx=key-ord('0')
            if idx<n: active=idx

        # speed
        elif key in (ord('+'),ord('=')):
            w=workers[active]; new=min(w.speed_idx+1,len(SPEED_STEPS)-1)
            w.speed_idx=new; w.send('speed',new)
            print(f"[Cam{active}] speed→{w.speed}x")
        elif key==ord('-'):
            w=workers[active]; new=max(w.speed_idx-1,0)
            w.speed_idx=new; w.send('speed',new)
            print(f"[Cam{active}] speed→{w.speed}x")

        # กรอ
        elif key==ord('d') or key_raw==KEY_RIGHT:
            workers[active].send('seek',+SEEK_SECONDS)
        elif key==ord('a') or key_raw==KEY_LEFT:
            workers[active].send('seek',-SEEK_SECONDS)

        # reset
        elif key==ord('r'):
            views[active].reset()

        # calibration — กด c แล้ว click 4 จุดในหน้าต่างนั้นได้เลย
        elif key==ord('c'):
            cal=views[active].calibrator
            if cal:
                cal.calibration_mode=not cal.calibration_mode
                cal.pts.clear()
                if cal.calibration_mode:
                    print(f"[Cam{active}] Calibration เปิด → click 4 จุดใน '{views[active].win_name}'")
                    print("  จุด 1+2 = counting line  |  จุด 3+4 = lane divider")
                else:
                    # บันทึกเมื่อปิด
                    views[active].save_calibration()
                    print(f"[Cam{active}] Calibration ปิด")

        # snapshot
        elif key==ord('s'):
            lf=views[active].last_frame
            if lf is not None:
                ts=datetime.now().strftime('%Y%m%d_%H%M%S')
                fname=f"snapshot_{active}_{ts}.jpg"
                cv2.imwrite(fname,lf)
                print(f"[Cam{active}] Snapshot: {fname}")

    # ── cleanup ──
    for v in views: v.destroy()
    cv2.destroyAllWindows()

    print("\n═══ สรุปผล ═══")
    for i,(v,w) in enumerate(zip(views,workers)):
        total_in  = sum(v.count_in.values())
        total_out = sum(v.count_out.values())
        total_ww  = sum(v.wrongway_count.values())
        print(f"\nCam {i:02d}: {w.title}")
        print(f"  IN       : {dict(v.count_in)}  (รวม {total_in})")
        print(f"  OUT      : {dict(v.count_out)}  (รวม {total_out})")
        if total_ww: print(f"  ย้อนศร   : {dict(v.wrongway_count)}")
        if helmet.enabled:
            print(f"  หมวก     : ใส่={v.moto_helmet}  ไม่ใส่={v.moto_nohelmet}")
        print(f"  CSV      : counts_{w.title}.csv")


if __name__ == '__main__':
    main()