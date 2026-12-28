#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-009-formal.tar.gz" 4c76c5643bedd4ecfcd87864bd9372bdfc073c00f1cba5014514a5d9b5ac0fa6 /tmp/labels
python /solution/oracle.py
avb submit
