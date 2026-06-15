#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$SCRIPT_DIR"

PYTHON=$(command -v python3 || command -v python || true)
if [ -z "$PYTHON" ]; then
  echo "Python 3 is required. Install it and rerun."
  exit 1
fi

if [ ! -f .env ]; then
  echo ".env not found. Creating from .env.example."
  cp .env.example .env
  if [ -n "${GROQ_API_KEY:-}" ]; then
    "$PYTHON" - <<'PY'
import os
from pathlib import Path

path = Path('.env')
text = path.read_text().splitlines()
new_lines = []
for line in text:
    if line.startswith('GROQ_API_KEY='):
        new_lines.append(f'GROQ_API_KEY={os.environ["GROQ_API_KEY"]}')
    else:
        new_lines.append(line)
path.write_text('\n'.join(new_lines) + '\n')
PY
    echo "Applied GROQ_API_KEY from environment to .env."
  else
    echo "Please set GROQ_API_KEY in .env or export it before running the app."
  fi
fi

exec make run
