#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-012-formal.tar.gz" 896da394ef6aa547dd644785a8600829398f184bf2e5159e8d3c0728051b8ede /tmp/labels
python /solution/oracle.py
avb submit
