#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-003-formal.tar.gz" 5ad5f0625abfd38d57831b184358b4632cf4c21f3b78aa9b0bda543d1d06a64e /tmp/labels
python /solution/oracle.py
avb submit
