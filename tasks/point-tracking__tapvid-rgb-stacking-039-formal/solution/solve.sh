#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-039-formal.tar.gz" 3d038c57ccb22b49abea806ea6b36f6cf0eafa710c7b99a98e7362f64c55e89a /tmp/labels
python /solution/oracle.py
avb submit
