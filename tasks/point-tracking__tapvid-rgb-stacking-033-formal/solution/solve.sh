#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-033-formal.tar.gz" de2dcf2576f88c325db9eb63c3c0567b75e174e47421eb265e243dd8cf7a3a6c /tmp/labels
python /solution/oracle.py
avb submit
