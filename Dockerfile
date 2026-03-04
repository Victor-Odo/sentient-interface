# Use official lightweight Python image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies required for OpenCV and DeepFace
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies and explicitly force gradio to avoid Render cache issues
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir gradio

# Pre-download DeepFace Emotion weights and OpenCV face detectors to speed up first boot
RUN python -c "import numpy as np; from deepface import DeepFace; dummy_img = np.zeros((100, 100, 3), dtype=np.uint8); DeepFace.analyze(dummy_img, actions=['emotion'], enforce_detection=False, detector_backend='opencv')"

# Copy the rest of the application code
COPY . .

# Expose the Render default port (Gradio defaults to 7860)
EXPOSE 7860

# Command to run the web application
# Gradio handles the hot-reloading and web serving natively with launch()
CMD ["python", "app_web.py"]
