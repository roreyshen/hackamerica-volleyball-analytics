#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/backend"

if [ ! -d venv ]; then
  echo "Creating virtual environment..."
  python3 -m venv venv
fi

source venv/bin/activate

echo "Installing/updating dependencies..."
pip install -q -r requirements.txt

echo ""
echo "Starting server at http://localhost:8001"
echo "Open http://localhost:8001 in your browser."
echo ""

exec uvicorn main:app --host 0.0.0.0 --port 8001 --reload
