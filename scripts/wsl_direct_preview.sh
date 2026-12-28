#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/SO101_Training"
# Use another model with SO101_CHECKPOINT=<run>/checkpoints/<step>/pretrained_model
checkpoint=$(realpath "${SO101_CHECKPOINT:-outputs/screwdriver_500_20261201_143054/checkpoints/001000/pretrained_model}")
mkdir -p direct_preview/vla
sftp -q -b - -i "$HOME/.ssh/drift_vm_ed25519" zmmm@192.168.146.135 <<'SFTP'
cd SO101_Project/vla
lcd direct_preview/vla
get __init__.py
get direct_preview.py
get remote_preview.py
get temporal.py
get collect.py
get infer_policy.py
get interfaces.py
SFTP
cd direct_preview
export HF_HOME="$HOME/SO101_Training/.hf-home" HF_LEROBOT_HOME="$HOME/SO101_Training/.lerobot" HF_HUB_OFFLINE=1
exec ../.venv/bin/python -u -m vla.direct_preview --gpu "$checkpoint" --rounds "${SO101_ROUNDS:-120}" "$@"
