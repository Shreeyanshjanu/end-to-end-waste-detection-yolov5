FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HOME=/home/user YOLO_CONFIG_DIR=/home/user/.config/Ultralytics \
    YOLO_AUTOINSTALL=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements.txt requirements-inference.txt ./
RUN pip install --no-cache-dir -r requirements.txt && pip check

COPY --chown=user:user app.py config.json ./
COPY --chown=user:user wasteDetection/__init__.py wasteDetection/inference.py wasteDetection/detector.py ./wasteDetection/
COPY --chown=user:user models/ ./models/
COPY --chown=user:user examples/ ./examples/
COPY --chown=user:user .streamlit/config.toml ./.streamlit/
USER user
RUN python -c "from wasteDetection.inference import Classifier; Classifier()"
EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860"]
