#!/usr/bin/env bash
# One-time setup: Python environment + the Franka Panda model.
set -euo pipefail
cd "$(dirname "$0")/.."

MENAGERIE_REV=0b8773ab17a2472e819ac366cd9f73d4df352435
PYTHON=${PYTHON:-python3.13}

[ -d .venv ] || "$PYTHON" -m venv .venv
.venv/bin/pip install -q -e ".[dev,learn]"

if [ ! -d third_party/mujoco_menagerie ]; then
  git clone -q --filter=blob:none --no-checkout \
    https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
fi
git -C third_party/mujoco_menagerie sparse-checkout set franka_emika_panda
git -C third_party/mujoco_menagerie checkout -q "$MENAGERIE_REV"
echo "Setup complete."
