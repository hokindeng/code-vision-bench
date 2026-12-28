#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-030-formal.tar.gz" 0da438d91ae23a5d0b7eaea92eb054b82727f756c73258f4d44e699eeb025a20 /tmp/labels
python /solution/oracle.py
avb submit
