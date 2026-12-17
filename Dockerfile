FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.source="https://github.com/prasadshinde-2005/End-to-End-text-emotion-detection"

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir --default-timeout=300 --retries=10 -r requirements.txt

COPY main.py .

COPY static/ ./static/

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]