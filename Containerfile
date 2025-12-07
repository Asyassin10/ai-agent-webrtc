FROM python:3.13-slim

# Install system dependencies including C++ compiler
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    curl \
    build-essential \
    python3-dev \
    libffi-dev \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install kokoro-onnx
# Copy application code
COPY local_voice_chat_advanced.py .
COPY harvard/ ./harvard/

# Create directory for Whisper models cache
RUN mkdir -p /root/.cache/huggingface

# Expose Gradio port
EXPOSE 7860

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Run the application
CMD ["python", "local_voice_chat_advanced.py", "--lang", "fr"]
