# The Hugging Face Space's Dockerfile: upload THIS file and deploy/huggingface/README.md
# to the Space (README, "Deploy"). It builds INTERVAI from the public GitHub repo, so no
# code, model or binary file is ever pushed to Hugging Face. Same steps as the repo's
# own Dockerfile, but the source comes from `git clone` instead of `COPY`.
# To deploy newer code: Space -> Settings -> "Factory rebuild" (fetches main again).
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 libegl1 libgles2 \
 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    INTERVAI_WEB=1
WORKDIR /home/user/app

# The branch or tag to deploy (main unless the build is told otherwise)
ARG INTERVAI_REPO=https://github.com/ghimirean/Final-Project-AI.git
ARG INTERVAI_REF=main
RUN git clone --depth 1 --branch "${INTERVAI_REF}" "${INTERVAI_REPO}" . && git log --oneline -1 && rm -rf .git

RUN grep -v '^triton' requirements.txt > /tmp/requirements.txt \
 && pip install --user --upgrade pip \
 && pip install --user -r /tmp/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

RUN python scripts/download_models.py

EXPOSE 7860
# API keys come only from the Space's secrets (environment variables).
CMD ["streamlit", "run", "dashboard.py", \
     "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", \
     "--server.enableXsrfProtection=false", "--server.fileWatcherType=none", \
     "--server.maxMessageSize=200", "--browser.gatherUsageStats=false"]
