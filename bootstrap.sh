#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$SCRIPT_DIR"

PYTHON=$(command -v python3 || command -v python || true)
if [ -z "$PYTHON" ]; then
  echo "Python 3 is required. Install it and rerun."
  exit 1
fi

if [ ! -d ".venv" ]; then
  "$PYTHON" -m venv .venv
fi

# shellcheck source=/dev/null
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example."
  if [ -n "${GROQ_API_KEY:-}" ]; then
    python - <<'PY'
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
  fi
else
  echo ".env already exists."
fi

echo "Bootstrap complete."
echo "Next steps: edit .env with your GROQ_API_KEY if needed, then run './run.sh' or 'make run'."
