# Emotional Interactive System

## Project Overview

This project demonstrates the **Affective Loop** in Human-Computer Interaction (HCI). It uses a webcam to sense user emotions and responds with visual feedback in real-time.

## Setup Instructions

1. **Environment:** Python 3.10 with `venv`.
2. **Dependencies:** `opencv-python`, `deepface`, `tf-keras`.
3. **Execution:** Run `python src/emotional_system.py`.

## Architecture

The system uses a **Multithreaded Producer-Consumer** architecture:

- **Thread A (Main):** Captures video and renders the UI at 30 FPS.
- **Thread B (Worker):** Runs DeepFace inference (~1 FPS) to prevent UI lag.

## Emotion-Response Mapping

- **Happy:** Yellow border + "Positive vibes detected!"
- **Sad:** Blue border + "Need a break?"
- **Angry:** Red border + "Deep breaths."
- **Neutral:** Grey border + "System Ready."

## Limitations

- **Lighting:** Low light reduces detection accuracy.
- **Latency:** There is a 500ms - 1000ms delay between expression and system response due to processing time.
- **Occlusion:** Glasses or hands covering the face may block detection.
