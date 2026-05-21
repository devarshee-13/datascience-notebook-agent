#!/usr/bin/env bash
# build_sandbox.sh — build the Apptainer .sif image for code execution
# Run this once on Tillicum (or any machine with apptainer installed).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
SIF="$ROOT/sandbox/ds_agent.sif"
DEF="$ROOT/sandbox/Apptainer.def"

if [[ ! -f "$DEF" ]]; then
    echo "✗ Apptainer.def not found at $DEF"
    exit 1
fi

echo "▶ Building Apptainer image: $SIF"
apptainer build --fakeroot "$SIF" "$DEF"
echo "✓ Image built: $SIF"
echo ""
echo "Set USE_APPTAINER=true and APPTAINER_SIF=$SIF in your .env to use it."
