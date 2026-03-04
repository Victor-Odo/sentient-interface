# Emotional Interactive System (Affective Loop)

## Project Overview

This project demonstrates the **Affective Loop** in Human-Computer Interaction (HCI). It uses a webcam to sense user emotions and responds with visual feedback in real-time, featuring a responsive, sci-fi inspired Heads Up Display (HUD). 

There are two ways to run this system depending on your needs: the **Web Application** (for cloud deployment) and the **Native Desktop Application** (for local CPU access).

---

## 🚀 1. The Web Application (Cloud/Browser)

The Web Application uses `Gradio` to serve a mobile-first, responsive web UI with advanced CSS glassmorphism and real-time WebRTC camera streaming.

**Execution:** 
```bash
python app.py
```
*(Runs locally on `http://localhost:7860`. Also compatible with Render and Hugging Face deployments via the included Dockerfile).*

---

## 💻 2. The Native Desktop Application (OpenCV)

The desktop application is a lightweight, natively rendered window using core OpenCV. It bypasses web browsers entirely.

**Execution:** 
```bash
python src/emotional_system.py
```

### Desktop Architecture
The desktop system uses a **Multithreaded Producer-Consumer** architecture:
- **Thread A (Main):** Captures video and renders the UI at a buttery 30 FPS.
- **Thread B (Worker):** Runs DeepFace AI inference exactly once every 1.5 seconds. This throttling prevents local CPU freezes while maintaining continuous smooth video playback.

---

## Setup Instructions

1. **Environment:** Python 3.10 with `venv`.
2. **Dependencies:** Install all required packages:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: The web application requires `gradio` and cloud deployments require `libgl1` system bindings for OpenCV).*

## Limitations & Notes

- **Lighting:** Low light reduces detection accuracy.
- **Occlusion:** Glasses or hands covering the face may block detection.
- **Latency:** There is an intended 1.5s AI throttle between expression and system response to guarantee system stability and prevent hardware thermal throttling.
