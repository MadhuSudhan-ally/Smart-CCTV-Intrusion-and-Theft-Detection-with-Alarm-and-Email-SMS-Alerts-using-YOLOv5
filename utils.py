import os, cv2, time, math, smtplib, ssl
import numpy as np
from email.message import EmailMessage

#Geometry helpers
def inside_polygon(point, polygon):
    if len(polygon) < 3: 
        return False
    return cv2.pointPolygonTest(np.array(polygon, np.int32), point, False) >= 0

def resize_keep_ratio(img, target_w=640):
    h, w = img.shape[:2]
    new_h = int(target_w * (h / w))
    resized = cv2.resize(img, (target_w, new_h))
    return resized, w / target_w, h / new_h

#File/logging helpers
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def timestamp():
    return time.strftime("%Y%m%d_%H%M%S")

def save_csv_row(csv_path, row):
    import csv
    with open(csv_path, 'a', newline='') as f:
        csv.writer(f).writerow(row)

#Email/alert helpers
def send_email(subject, body, sender, password, to_addr,
               smtp_server="smtp.gmail.com", smtp_port=465, attachment=None):
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = sender, to_addr, subject
    msg.set_content(body)
    if attachment and os.path.exists(attachment):
        with open(attachment, "rb") as f:
            data = f.read()
        msg.add_attachment(data, maintype="image", subtype="jpeg",
                           filename=os.path.basename(attachment))
    with smtplib.SMTP_SSL(smtp_server, smtp_port, context=ssl.create_default_context()) as s:
        s.login(sender, password)
        s.send_message(msg)

#Simple centroid distance
def dist(a, b):
    """Euclidean distance between two (x,y) points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])
