#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-037-formal.tar.gz" 638b92a6f7a77ee8f2d5a199a45f8c90c9340d76778bf1de39ebc2736c5eacf6 /tmp/labels
python /solution/oracle.py
avb submit
