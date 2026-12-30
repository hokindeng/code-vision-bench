#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-035-formal.tar.gz" 2b2d06f621d95ba53e9f534e10f4c6b3aff7d7d065a9140cbcb8d0befd2c1ee7 /tmp/labels
python /solution/oracle.py
avb submit
