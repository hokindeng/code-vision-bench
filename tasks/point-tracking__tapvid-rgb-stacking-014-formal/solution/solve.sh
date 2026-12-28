#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-014-formal.tar.gz" f1d7d6a8970486d1addd6c57f5922c81d229ef237a0556e3f8ea9d2bab4b0f46 /tmp/labels
python /solution/oracle.py
avb submit
