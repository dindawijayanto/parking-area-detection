FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PARKIR_HOST=0.0.0.0 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY deploy/huggingface/requirements-docker.txt /tmp/requirements-docker.txt
RUN pip install --no-cache-dir -r /tmp/requirements-docker.txt && rm -f /tmp/requirements-docker.txt

COPY app /app/app
COPY src /app/src
COPY data/annotations /app/data/annotations
COPY data/raw/frames /app/data/raw/frames
COPY data/raw/orig_full /app/data/raw/orig_full
COPY data/raw/raw_05-11-2026_afternoon_top_Dinda.mp4 /app/data/raw/raw_05-11-2026_afternoon_top_Dinda.mp4
COPY data/raw/raw_09-11-2026_morning_top_Dinda.mp4 /app/data/raw/raw_09-11-2026_morning_top_Dinda.mp4
COPY masking-parkir/public/dataset /app/masking-parkir/public/dataset
COPY results/pcd_eval/best_config.json /app/results/pcd_eval/best_config.json
COPY results/dl_kaggle /app/results/dl_kaggle
COPY results/stage2_hybrid /app/results/stage2_hybrid
COPY results/v4_tuned_fullframe /app/results/v4_tuned_fullframe
COPY results/dinda_vs_ours/v1_dinda_xgb.joblib /app/results/dinda_vs_ours/v1_dinda_xgb.joblib
COPY results/dinda_vs_ours/v1_dinda_rf.joblib /app/results/dinda_vs_ours/v1_dinda_rf.joblib
COPY models /app/models

EXPOSE 7860

CMD ["python", "app/video_parking_web.py"]
