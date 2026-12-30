# One container, one port: builds the web page, then serves it with the agent.
# Needs no GPU: speech and language models are hosted, and the turn detector
# is a 2 MB ONNX file.
FROM node:22-slim AS web
WORKDIR /web
# The lockfile first, so a source-only change does not reinstall everything.
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 HOST=0.0.0.0
WORKDIR /app
# onnxruntime's Linux wheels link against OpenMP.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY run_alat.py ./
COPY alat/ ./alat/
COPY data/ ./data/
COPY --from=web /web/dist ./web/dist
EXPOSE 7870
CMD ["python", "run_alat.py"]
