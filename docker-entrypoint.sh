#!/bin/sh
# Serves GET /health, GET /agents and POST /answer on $PORT.
set -e

echo "starting HTTP service on port ${PORT:-8080}"
exec python -m records_agent.app
