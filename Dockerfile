FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    HOME=/tmp

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt waitress==3.0.2
RUN mkdir /app/instance && chown 10001:10001 /app/instance

COPY bundle/ bundle/
COPY notebooks/01_corpus_preparation/corpus.py notebooks/01_corpus_preparation/
COPY static/ static/
COPY templates/ templates/
COPY app.py pipeline.py ./

USER 10001:10001
EXPOSE 8766
HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request as u; d=json.load(u.urlopen('http://127.0.0.1:8766/health',timeout=4)); exit(d.get('status')!='ready' or d.get('products')!=9)"]
CMD ["waitress-serve", "--listen=0.0.0.0:8766", "--threads=2", "--call", "app:create_app"]
