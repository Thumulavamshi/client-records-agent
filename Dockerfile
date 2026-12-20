# Builds the answer service: it listens on $PORT and reads BOOK_PATH,
# MARKET_PATH, LLM_BASE_URL and LLM_API_KEY from the environment.
#
# The service is designed to run on a network whose only route out is the LLM
# endpoint, so nothing here may reach for a package index, a provider or a
# telemetry endpoint at run time. Everything is installed at build time; Agno's
# telemetry is disabled explicitly in code, where it would otherwise default to
# on.
#
#   docker build -t client-records-agent .
#   docker run -p 8080:8080 -v "$PWD/examples:/data:ro" client-records-agent
FROM python:3.12-slim

# Fail fast and log straight through: a buffered crash on question one is a
# crash nobody can diagnose from the transcript.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so the layer caches across code changes. Versions are
# pinned in requirements.txt and built exactly as they stand.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Only the service source. The book and the market file arrive as read-only
# mounts at BOOK_PATH and MARKET_PATH -- baking client data into an image would
# be the wrong handling of it even when the data is synthetic.
COPY src/ ./src/
COPY docker-entrypoint.sh ./
RUN chmod +x docker-entrypoint.sh

ENV PYTHONPATH=/app/src \
    PORT=8080 \
    BOOK_PATH=/data/sample_book.json \
    MARKET_PATH=/data/sample_market.json

# Nothing here needs to write to the filesystem or run privileged.
RUN useradd --create-home --uid 10001 app \
    && chown -R app:app /app
USER app

EXPOSE 8080

# GET /health stays 503 until both datasets are indexed and the roster is
# constructible. Using the stdlib rather
# than curl, which is not in the slim image.
HEALTHCHECK --interval=5s --timeout=3s --start-period=45s --retries=6 \
    CMD python -c "import os,urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8080')+'/health', timeout=2).status==200 else 1)"

CMD ["./docker-entrypoint.sh"]
