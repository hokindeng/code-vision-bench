#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-048-formal.tar.gz" 768f4747194997eb62a04e42d5619c99bd0530e4be5d24594f8acb294695eabe /tmp/labels
python /solution/oracle.py
avb submit
