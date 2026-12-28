#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-000-formal.tar.gz" 73828bc0912a9c2dc51e10ac8aaf3654cd64d47cfc27817fdb2765f70fb44c82 /tmp/labels
python /solution/oracle.py
avb submit
