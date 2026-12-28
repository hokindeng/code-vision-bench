#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-021-formal.tar.gz" 7a60e2b99a40a5ce2346707c767e5c1eaf9c161f933799670c1be927445dafae /tmp/labels
python /solution/oracle.py
avb submit
