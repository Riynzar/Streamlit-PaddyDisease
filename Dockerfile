FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PADDY_CACHE_ALL_MODELS=true \
    HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH"

# Dependensi sistem minimal untuk opencv-python-headless & scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (standar keamanan Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

# Instal PyTorch CPU-only terlebih dahulu (jauh lebih ringan & cepat build dibanding wheel CUDA)
RUN pip install --user --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user requirements.txt ./
RUN pip install --user --no-cache-dir -r requirements.txt

# Salin file aplikasi & bobot model
COPY --chown=user .streamlit/ ./.streamlit/
COPY --chown=user src/ ./src/
COPY --chown=user models/ ./models/
COPY --chown=user app.py ./

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
