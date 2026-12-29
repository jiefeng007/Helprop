#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --check --quiet SHA256SUMS
python3.11 -B test_study.py
python3.11 -B verify_cpu.py
python3.11 -B test_radial_cap.py
python3.11 -B test_signed.py
python3.11 -B test_origin_crossing.py
