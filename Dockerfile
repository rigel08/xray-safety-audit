# CPU-only image for the demo API. Build after running `python -m src.bundle`:
#   docker build -t xray-audit .
#   docker run --rm -p 8000:8000 xray-audit
FROM python:3.11-slim
WORKDIR /app

RUN pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY src/ src/
COPY api/ api/
COPY checkpoints/deploy_bundle.pt checkpoints/deploy_bundle.pt

RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
