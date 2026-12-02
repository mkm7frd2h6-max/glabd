#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/common.sh

run python -m src.utils.summary graph
