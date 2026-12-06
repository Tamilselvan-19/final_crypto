FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=5000

WORKDIR /app

# libgomp1 is required by the TensorFlow CPU runtime on slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

EXPOSE 5000

# Models live in /app/models. Mount a volume there if you want trained
# weights to survive container restarts, or use the dashboard Train button.
CMD ["python", "serve.py"]
