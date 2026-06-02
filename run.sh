#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d venv ]; then
    python3 -m venv venv
fi

source venv/bin/activate

if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env from .env.example — edit .env to add your NVIDIA_API_KEY"
fi

set -a; source .env; set +a 2>/dev/null || true

pip install -q -r requirements.txt

echo "Starting Law RAG API on http://0.0.0.0:8000"
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
