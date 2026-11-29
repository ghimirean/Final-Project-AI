# INTERVAI as a web app (Hugging Face Spaces, Docker SDK, free CPU).
#   docker build -t intervai .
#   docker run -p 7860:7860 -e GROQ_API_KEY=... -e RAPIDAPI_KEY=... intervai   # keys optional (Demo mode needs none)
# Then open http://localhost:7860. Details: README, "Deploy".
FROM python:3.11-slim

# ffmpeg converts the browser's recordings; libgl1/libglib/libegl/libgles are what
# OpenCV and MediaPipe load at import time on Linux.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 libegl1 libgles2 \
 && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000: install and download everything as that user,
# so the model caches in /home/user/.cache are readable at run time.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    INTERVAI_WEB=1
WORKDIR /home/user/app

# CPU-only torch (the extra index has the same version without the multi-GB GPU libraries);
# triton is GPU-only, so it is left out.
COPY --chown=user requirements.txt .
RUN grep -v '^triton' requirements.txt > /tmp/requirements.txt \
 && pip install --user --upgrade pip \
 && pip install --user -r /tmp/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# The app, then every model, at build time (Whisper base.en, MiniLM, MediaPipe; our NER
# model is in git). A visitor never waits for a download.
COPY --chown=user . .
RUN python scripts/download_models.py

EXPOSE 7860
# Headless Streamlit on the port Spaces expects. XSRF protection is off because Spaces
# show the app inside an iframe, where its cookie is blocked and uploads would fail.
# API keys come only from environment variables (Space secrets), never from a file in the image.
CMD ["streamlit", "run", "dashboard.py", \
     "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", \
     "--server.enableXsrfProtection=false", "--server.fileWatcherType=none", \
     "--server.maxMessageSize=200", "--browser.gatherUsageStats=false"]
