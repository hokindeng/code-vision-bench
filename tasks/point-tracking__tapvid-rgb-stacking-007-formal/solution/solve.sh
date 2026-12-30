#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-007-formal.tar.gz" 3b5c8c12e3c01bd47fb2de89a9699cacd0487026fd0bf9837ffe2f95ca443137 /tmp/labels
python /solution/oracle.py
avb submit
