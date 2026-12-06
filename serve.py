"""Production entry point (Waitress WSGI server).

Local run:
    python serve.py

Deployment platforms (Render, Railway, Fly.io, Docker, ...) can start the app
with this file; it reads HOST / PORT / WEB_THREADS from the environment.
"""

import os

from waitress import serve

from app import app

if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    threads = int(os.environ.get("WEB_THREADS", "6"))

    print(f"🚀 Serving Crypto AI Predictor on http://{host}:{port}")
    serve(app, host=host, port=port, threads=threads, channel_timeout=300)
