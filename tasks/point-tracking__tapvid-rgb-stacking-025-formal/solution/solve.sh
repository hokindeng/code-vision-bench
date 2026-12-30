#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-025-formal.tar.gz" 1948f74bcb3a811450a1aaf11a3aed1d52c2af4e5b084d4021a8eb161836da2c /tmp/labels
python /solution/oracle.py
avb submit
