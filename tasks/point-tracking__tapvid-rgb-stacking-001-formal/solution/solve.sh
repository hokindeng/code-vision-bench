#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-001-formal.tar.gz" 8d574a8514c6a24c4600a4469b63807c439f9488d985c0263805b35560139657 /tmp/labels
python /solution/oracle.py
avb submit
