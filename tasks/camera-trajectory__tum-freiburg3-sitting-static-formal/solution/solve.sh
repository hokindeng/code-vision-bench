#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-sitting-static-formal.tar.gz" 0649086c3a14f1528f5c81e8e6a94547859db48c8df112f596822a1b1b7eab79 /tmp/labels
python /solution/oracle.py
avb submit
