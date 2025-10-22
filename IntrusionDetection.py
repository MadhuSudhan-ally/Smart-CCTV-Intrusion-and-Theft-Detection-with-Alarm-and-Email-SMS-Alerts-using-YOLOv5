import cv2
import torch
import numpy as np
import pygame
import os
import time
import csv
from datetime import datetime
import math
from collections import OrderedDict
import smtplib
import ssl
from email.message import EmailMessage

#Configuration
VIDEO_PATH = "thief_video.mp4"
ALARM_PATH = "alarm.wav"
OUT_DIR = "Detected Photos"
CSV_LOG = "detections_log.csv"
EXPORT_VIDEO = True                     
EXPORT_PATH = "annotated_output.mp4"

TARGET_CLASSES = ['car', 'bus', 'truck', 'person']
SAVE_PERSON_MASK = True                 
SAVE_FULL_FRAME = True                
NUMBER_OF_PHOTOS = 200                 

CONFIDENCE_THRESHOLD = 0.25             
IOU_THRESHOLD = 0.45                    
TARGET_WIDTH = 640                      
MIN_POLY_POINTS = 3

#Tracking params
MAX_DISAPPEARED = 20                    
MAX_DISTANCE = 120.0                   

#Duplicate save control (per-ID)
ID_SAVE_COOLDOWN = 6.0                 

#Alerts (Email/SMS)
ALERTS_ENABLED = False                  
ALERT_COOLDOWN = 60.0                   
ALERT_CLASSES = ['person']             
EMAIL_ENABLED = False                   
SMS_ENABLED = False                    

#Email config 
EMAIL_SMTP_SERVER = "smtp.gmail.com"
EMAIL_SMTP_PORT = 465
EMAIL_SENDER = "your_email@example.com"
EMAIL_PASSWORD = "your_app_password"   
EMAIL_TO = "dest_email@example.com"

TWILIO_SID = "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
TWILIO_AUTH_TOKEN = "your_auth_token"
TWILIO_FROM = "+1XXXXXXXXXX"
SMS_TO = "+91XXXXXXXXXX"

# Folders & CSV
os.makedirs(OUT_DIR, exist_ok=True)
csv_path = os.path.join(OUT_DIR, CSV_LOG)
if not os.path.exists(csv_path):
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp","event","id","class","confidence","x1","y1","x2","y2",
            "saved_file","full_frame_saved"
        ])

# Audio (pygame)
pygame.init()
pygame.mixer.init()
alarm_sound = pygame.mixer.Sound(ALARM_PATH) if os.path.exists(ALARM_PATH) else None
alarm_channel = pygame.mixer.Channel(1)
alarm_enabled = True

# YOLOv5
print("Loading YOLOv5 model…")
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
model.conf = CONFIDENCE_THRESHOLD
model.iou = IOU_THRESHOLD

# Video capture & writer
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Unable to open video: {VIDEO_PATH}")

fps_src = cap.get(cv2.CAP_PROP_FPS)
if fps_src <= 0: fps_src = 25.0
w_src = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h_src = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = None
recording = EXPORT_VIDEO
if EXPORT_VIDEO:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(EXPORT_PATH, fourcc, fps_src, (w_src, h_src))

# Centroid Tracker
class CentroidTracker:
    def __init__(self, maxDisappeared=50, maxDistance=100.0):
        self.nextObjectID = 1
        self.objects = OrderedDict()          # id -> centroid (cx,cy)
        self.bboxes = OrderedDict()           # id -> bbox (x1,y1,x2,y2)
        self.classes = OrderedDict()          # id -> str
        self.confidences = OrderedDict()      # id -> float
        self.disappeared = OrderedDict()      # id -> int
        self.lastSeen = OrderedDict()         # id -> time.time()
        self.maxDisappeared = maxDisappeared
        self.maxDistance = maxDistance

    def register(self, centroid, bbox, cls, conf):
        oid = self.nextObjectID
        self.objects[oid] = centroid
        self.bboxes[oid] = bbox
        self.classes[oid] = cls
        self.confidences[oid] = conf
        self.disappeared[oid] = 0
        self.lastSeen[oid] = time.time()
        self.nextObjectID += 1
        return oid

    def deregister(self, objectID):
        for d in (self.objects, self.bboxes, self.classes, self.confidences, self.disappeared, self.lastSeen):
            d.pop(objectID, None)

    def update(self, rects, classes, confs):
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            return self.objects, self.bboxes, self.classes, self.confidences

        inputCentroids = []
        for (x1,y1,x2,y2) in rects:
            inputCentroids.append(((x1+x2)//2, (y1+y2)//2))
        inputCentroids = np.array(inputCentroids)

        if len(self.objects) == 0:
            for i in range(len(rects)):
                self.register(tuple(inputCentroids[i]), rects[i], classes[i], confs[i])
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = np.array(list(self.objects.values()))
            D = np.linalg.norm(objectCentroids[:, None, :] - inputCentroids[None, :, :], axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows = set()
            usedCols = set()

            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols:
                    continue
                if D[row, col] > self.maxDistance:
                    continue
                objectID = objectIDs[row]
                self.objects[objectID] = tuple(inputCentroids[col])
                self.bboxes[objectID] = rects[col]
                self.classes[objectID] = classes[col]
                self.confidences[objectID] = confs[col]
                self.disappeared[objectID] = 0
                self.lastSeen[objectID] = time.time()
                usedRows.add(row)
                usedCols.add(col)

            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            for row in unusedRows:
                objectID = objectIDs[row]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            unusedCols = set(range(0, inputCentroids.shape[0])).difference(usedCols)
            for col in unusedCols:
                self.register(tuple(inputCentroids[col]), rects[col], classes[col], confs[col])

        return self.objects, self.bboxes, self.classes, self.confidences

tracker = CentroidTracker(MAX_DISAPPEARED, MAX_DISTANCE)

id_last_saved = {}

pts = []                  
show_roi = True
paused = False
saved_count = 0
fps_disp = 0.0
t_prev = time.time()

PANEL_H = 48
BTN_PAD = 8
BTN_W = 140
BTN_H = 32
buttons = [
    ("Pause/Play [P]", "toggle_pause"),
    ("ROI Toggle [V]", "toggle_roi"),
    ("Clear ROI [C]", "clear_roi"),
    ("Alarm On/Off [A]", "toggle_alarm"),
    ("Snapshot [S]", "snapshot"),
    ("Record On/Off [R]", "toggle_record"),
    ("Alerts On/Off", "toggle_alerts"),
]

dragging_idx = None

def inside_polygon(point, polygon):
    polygon = np.array(polygon, dtype=np.int32)
    if len(polygon) < MIN_POLY_POINTS:
        return False
    res = cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False)
    return res >= 0

def preprocess_for_model(frame_orig, target_width=TARGET_WIDTH):
    h, w = frame_orig.shape[:2]
    new_w = target_width
    new_h = int(new_w * (h / w))
    resized = cv2.resize(frame_orig, (new_w, new_h))
    sx = w / new_w
    sy = h / new_h
    return resized, sx, sy

# Alerts
_last_alert_time = 0.0

def maybe_send_alert(cls_name, conf, frame_path=None):
    global _last_alert_time
    if not ALERTS_ENABLED:
        return
    now = time.time()
    if now - _last_alert_time < ALERT_COOLDOWN:
        return
    _last_alert_time = now
    msg = f"ALERT: {cls_name} detected (conf={conf:.2f}) at {datetime.now().isoformat()}"
    if EMAIL_ENABLED:
        try:
            send_email("Detection Alert", msg, frame_path)
        except Exception as e:
            print("Email failed:", e)
    if SMS_ENABLED:
        try:
            send_sms(msg)
        except Exception as e:
            print("SMS failed:", e)

def send_email(subject, body, attachment_path=None):
    context = ssl.create_default_context()
    em = EmailMessage()
    em["From"] = EMAIL_SENDER
    em["To"] = EMAIL_TO
    em["Subject"] = subject
    em.set_content(body)
    if attachment_path and os.path.exists(attachment_path):
        with open(attachment_path, "rb") as f:
            data = f.read()
        em.add_attachment(data, maintype="image", subtype="jpeg", filename=os.path.basename(attachment_path))
    with smtplib.SMTP_SSL(EMAIL_SMTP_SERVER, EMAIL_SMTP_PORT, context=context) as smtp:
        smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
        smtp.send_message(em)
    print("Email alert sent.")

def send_sms(message_text):
    print("SMS alert (stub):", message_text)

# Mouse & buttons
button_rects = []

def layout_buttons(display_w):
    global button_rects
    x = BTN_PAD
    y = (PANEL_H - BTN_H) // 2
    rects = []
    for (label, action) in buttons:
        rects.append((label, action, (x, y, x + BTN_W, y + BTN_H)))
        x += BTN_W + BTN_PAD
    button_rects = rects

def draw_panel(img, alerts_enabled, recording):
    cv2.rectangle(img, (0,0), (img.shape[1], PANEL_H), (30,30,30), -1)
    for (label, action, (x1,y1,x2,y2)) in button_rects:
        cv2.rectangle(img, (x1,y1), (x2,y2), (80,80,80), -1)
        cv2.rectangle(img, (x1,y1), (x2,y2), (160,160,160), 1)
        cv2.putText(img, label, (x1+8, y1+22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240,240,240), 1)
    # status lights
    cv2.putText(img, f"Alerts: {'ON' if alerts_enabled else 'OFF'}", (img.shape[1]-220, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0) if alerts_enabled else (0,0,255), 2)
    cv2.putText(img, f"REC: {'ON' if recording else 'OFF'}", (img.shape[1]-220, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255) if recording else (200,200,200), 2)

def handle_panel_click(x,y):
    global paused, show_roi, alarm_enabled, recording, pts, ALERTS_ENABLED
    for (label, action, (x1,y1,x2,y2)) in button_rects:
        if x1 <= x <= x2 and y1 <= y <= y2:
            if action == "toggle_pause":
                paused = not paused
            elif action == "toggle_roi":
                show_roi = not show_roi
            elif action == "clear_roi":
                pts = []
            elif action == "toggle_alarm":
                alarm_enabled = not alarm_enabled
                if not alarm_enabled:
                    alarm_channel.stop()
            elif action == "snapshot":
                manual_snapshot()
            elif action == "toggle_record":
                toggle_recording()
            elif action == "toggle_alerts":
                ALERTS_ENABLED = not ALERTS_ENABLED

def manual_snapshot():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    fname = f"manual_snapshot_{ts}.jpg"
    path = os.path.join(OUT_DIR, fname)
    cv2.imwrite(path, last_frame_orig)
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().isoformat(), "manual_snapshot", "", "", "", "", "", "", "", fname, 1])
    print("Manual snapshot saved:", path)

def toggle_recording():
    global recording, writer
    recording = not recording
    if recording and writer is None:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(EXPORT_PATH, fourcc, fps_src, (w_src, h_src))
    print("Recording:", recording)

def draw_polygon_mouse(event, x, y, flags, param):
    # route clicks in panel area to buttons
    global pts, dragging_idx
    if y < PANEL_H:
        if event == cv2.EVENT_LBUTTONDOWN:
            handle_panel_click(x,y)
        return
    # adjust y for panel offset -> ROI points live in the display area below panel
    y_adj = y - PANEL_H
    if event == cv2.EVENT_LBUTTONDOWN:
        # drag existing point if near
        for i, p in enumerate(pts):
            if math.hypot(p[0] - x, p[1] - y_adj) < 10:
                dragging_idx = i
                return
        pts.append([x, y_adj])
    elif event == cv2.EVENT_MOUSEMOVE and dragging_idx is not None:
        pts[dragging_idx] = [x, y_adj]
    elif event == cv2.EVENT_LBUTTONUP:
        dragging_idx = None
    elif event == cv2.EVENT_RBUTTONDOWN:
        if pts:
            pts.pop()

cv2.namedWindow("Video")
cv2.setMouseCallback("Video", draw_polygon_mouse)

# Main loop
saved_count = 0
last_frame_orig = None

while True:
    if not paused:
        ret, frame_orig = cap.read()
        if not ret or frame_orig is None:
            print("End of video.")
            break
        last_frame_orig = frame_orig.copy()

    t_now = time.time()
    dt = t_now - t_prev
    if dt > 0:
        fps_disp = 0.9 * fps_disp + 0.1 * (1.0/dt) if fps_disp != 0 else 1.0/dt
    t_prev = t_now

    frame_resized, sx, sy = preprocess_for_model(last_frame_orig, TARGET_WIDTH)
    display_w = frame_resized.shape[1]
    display_h = frame_resized.shape[0]
    if not button_rects or button_rects[-1][2][2] > display_w:
        layout_buttons(display_w)

    results = model(frame_resized)
    det = results.pandas().xyxy[0]

    rects, cls_list, conf_list = [], [], []
    for _, row in det.iterrows():
        cls_name = str(row['name'])
        if cls_name not in TARGET_CLASSES: 
            continue
        conf = float(row['confidence'])
        x1r, y1r, x2r, y2r = map(int, [row['xmin'], row['ymin'], row['xmax'], row['ymax']])
        x1 = int(x1r * sx); y1 = int(y1r * sy); x2 = int(x2r * sx); y2 = int(y2r * sy)
        rects.append((x1,y1,x2,y2))
        cls_list.append(cls_name)
        conf_list.append(conf)

    objects, bboxes, classes, confidences = tracker.update(rects, cls_list, conf_list)

    annot_orig = last_frame_orig.copy()

    has_roi = len(pts) >= MIN_POLY_POINTS
    pts_resized = np.array(pts, dtype=np.int32) if has_roi else None
    pts_orig = None
    if has_roi:
        pts_orig = np.array([[int(p[0]*sx), int(p[1]*sy)] for p in pts], dtype=np.int32)
        ov = annot_orig.copy()
        cv2.fillPoly(ov, [pts_orig], (0,255,0))
        annot_orig = cv2.addWeighted(ov, 0.08, annot_orig, 0.92, 0)

    for oid in list(objects.keys()):
        (cx, cy) = objects[oid]
        (x1,y1,x2,y2) = bboxes[oid]
        cls_name = classes[oid]
        conf = confidences[oid]

        color = (0,0,255) if cls_name == 'person' else (255,255,0)
        cv2.rectangle(annot_orig, (x1,y1), (x2,y2), color, 2)
        cv2.circle(annot_orig, (int(cx), int(cy)), 3, (0,255,255), -1)
        cv2.putText(annot_orig, f"ID {oid} {cls_name} {conf:.2f}", (x1, max(10, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if has_roi and cls_name == 'person':
            if inside_polygon((cx, cy), pts_orig):
                t_last = id_last_saved.get(oid, 0.0)
                if (time.time() - t_last) >= ID_SAVE_COOLDOWN and saved_count < NUMBER_OF_PHOTOS:
                    mask = np.zeros_like(last_frame_orig)
                    box_pts = np.array([[x1,y1],[x1,y2],[x2,y2],[x2,y1]], dtype=np.int32).reshape((-1,1,2))
                    cv2.fillPoly(mask, [box_pts], (255,255,255))
                    person_crop = cv2.bitwise_and(last_frame_orig, mask) if SAVE_PERSON_MASK else None

                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    base = f"{cls_name}_ID{oid}_{ts}"
                    saved_file = ""
                    if SAVE_PERSON_MASK and person_crop is not None:
                        p_path = os.path.join(OUT_DIR, f"{base}_mask.jpg")
                        cv2.imwrite(p_path, person_crop)
                        saved_file = os.path.basename(p_path)
                    frame_file = ""
                    if SAVE_FULL_FRAME:
                        f_path = os.path.join(OUT_DIR, f"{base}_frame.jpg")
                        cv2.imwrite(f_path, last_frame_orig)
                        frame_file = os.path.basename(f_path)

                    saved_count += 1
                    id_last_saved[oid] = time.time()

                    with open(csv_path, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            datetime.now().isoformat(),"auto_save",oid,cls_name,f"{conf:.3f}",
                            x1,y1,x2,y2,
                            saved_file or frame_file,
                            int(SAVE_FULL_FRAME)
                        ])

                    # Alarm & alerts
                    if alarm_enabled and alarm_sound is not None and not alarm_channel.get_busy():
                        alarm_channel.play(alarm_sound)
                    if cls_name in ALERT_CLASSES:
                        # attach full-frame if available
                        attach_path = os.path.join(OUT_DIR, frame_file) if frame_file else None
                        maybe_send_alert(cls_name, conf, attach_path)

    if recording and writer is not None:
        writer.write(annot_orig)

    display = np.zeros((PANEL_H + display_h, display_w, 3), dtype=np.uint8)
    draw_panel(display, ALERTS_ENABLED, recording)
    view = frame_resized.copy()
    if show_roi and has_roi:
        ov = view.copy()
        cv2.fillPoly(ov, [pts_resized], (0,255,0))
        view = cv2.addWeighted(ov, 0.12, view, 0.88, 0)
        cv2.polylines(view, [pts_resized], True, (0,255,0), 2)
        for p in pts_resized:
            cv2.circle(view, (p[0], p[1]), 4, (0,255,0), -1)

    for oid in list(objects.keys()):
        (x1,y1,x2,y2) = bboxes[oid]
        cls_name = classes[oid]
        color = (0,0,255) if cls_name == 'person' else (255,255,0)
        x1r, y1r = int(x1/sx), int(y1/sy)
        x2r, y2r = int(x2/sx), int(y2/sy)
        cv2.rectangle(view, (x1r,y1r), (x2r,y2r), color, 2)
        cv2.putText(view, f"ID {oid}", (x1r, max(10, y1r-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # HUD stats
    cv2.putText(view, f"FPS: {fps_disp:.1f}", (10, view.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(view, f"Saved: {saved_count}", (120, view.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    display[PANEL_H:PANEL_H+display_h, 0:display_w] = view
    cv2.imshow("Video", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('p'):
        paused = not paused
    elif key == ord('v'):
        show_roi = not show_roi
    elif key == ord('c'):
        pts = []
    elif key == ord('a'):
        alarm_enabled = not alarm_enabled
        if not alarm_enabled:
            alarm_channel.stop()
    elif key == ord('s'):
        manual_snapshot()
    elif key == ord('r'):
        toggle_recording()

# clean up
cap.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
print("Done. Exported video:", EXPORT_PATH if recording else "(recording disabled)")
