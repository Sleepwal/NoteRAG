FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
COPY src/ src/ 2>/dev/null || true

RUN pip install --no-cache-dir .

COPY . .

EXPOSE 7860

ENV NOTES_DIR=/app/notes
ENV INDEX_DIR=/app/index
ENV WEB_HOST=0.0.0.0
ENV WEB_PORT=7860

VOLUME ["/app/notes", "/app/index", "/app/data"]

CMD ["python", "main.py", "--web"]
