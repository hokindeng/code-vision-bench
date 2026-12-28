#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-044-formal.tar.gz" 5df3956caf86b283d5a68bb8510c80df06f869ab415b0df89cafcb306f45d0d1 /tmp/labels
python /solution/oracle.py
avb submit
