# Use official lightweight Python image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies required for OpenCV and DeepFace
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download DeepFace Emotion weights to speed up first boot
RUN python -c "from deepface import DeepFace; DeepFace.build_model('Emotion')"

# Copy the rest of the application code
COPY . .

# Expose the Render default port (Gradio defaults to 7860)
EXPOSE 7860

# Command to run the web application
# Gradio handles the hot-reloading and web serving natively with launch()
CMD ["python", "app_web.py"]
