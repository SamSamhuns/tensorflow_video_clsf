# Training image. The code is not in the image: mount the repository, see README.md
FROM python:3.12-slim

# libraries that opencv-python loads
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /tensorflow_training

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=100 -r requirements.txt
