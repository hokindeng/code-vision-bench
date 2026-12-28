#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-022-formal.tar.gz" aaba13f96b8451a3af576b953465ecd9e6f0c6dbdaa3c27ffd71e3ef34a50269 /tmp/labels
python /solution/oracle.py
avb submit
