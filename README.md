# Smart-CCTV-Intrusion-and-Theft-Detection-with-Alarm-and-Email-SMS-Alerts-using-YOLOv5
A real-time AI-powered intrusion and theft detection system using YOLOv5 and OpenCV. Features ROI-based tracking, centroid-ID assignment, alarm activation, image logging, and automated email/SMS alerts with annotated MP4 video export for smart surveillance applications.

# 🔍 ROI YOLOv5 Tracker & Smart Alert System

A **real-time intelligent surveillance and monitoring system** built with **YOLOv5**, **OpenCV**, and **PyTorch**.  
It detects, tracks, and alerts when target objects (like people or vehicles) enter a **user-defined Region of Interest (ROI)** on video.

This system is ideal for **security monitoring, restricted-area surveillance, and automated alerting** — with support for:
- 🎯 **Custom ROI Polygon Drawing**
- 🧍 **Centroid-Based Object Tracking with Persistent IDs**
- 🧠 **YOLOv5 Object Detection (Pretrained on COCO)**
- 🔔 **Alarm Triggering + Image Capture**
- 📧 **Email / SMS Notifications**
- 🖥️ **On-Screen Control Panel**
- 🎥 **Automatic Annotated MP4 Export**
- 📂 **Data Logging and Image Storage**

---

## 🏗️ Project Overview

This application detects specific object classes (default: **person, car, bus, truck**) using **YOLOv5** and monitors if they enter a defined ROI region.  
Once a person enters the restricted zone, it:
- Highlights the target,
- Plays an alarm sound,
- Saves captured frames (both masked and full),
- Logs details to a CSV file,
- Optionally sends **email/SMS alerts**, and
- Records an **annotated video** with all detections.

---

## 🧩 Features

| Feature | Description |
|----------|-------------|
| 🎯 **ROI Polygon Drawing** | Define any custom area using mouse clicks. |
| 🧍 **Centroid Tracking** | Objects retain stable IDs even across frames. |
| 🔔 **Smart Alarm System** | Plays an alarm when a target enters ROI. |
| 📷 **Auto Image Saving** | Saves cropped and full-frame captures with timestamped filenames. |
| 🧾 **Logging System** | All detections logged in `detections_log.csv`. |
| 🎥 **Video Export** | Generates annotated MP4 of the full detection session. |
| 📧 **Email & SMS Alerts** | Sends alert messages with image attachments. |
| 🖥️ **On-Screen Control Panel** | Interactive UI for toggling features in real-time. |
| ⚙️ **Modular Architecture** | Clean separation of logic in `utils.py` and optional `tracker.py`. |

---

## 📂 Folder Structure

