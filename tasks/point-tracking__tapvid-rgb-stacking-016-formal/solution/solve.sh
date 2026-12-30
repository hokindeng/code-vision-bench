#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-016-formal.tar.gz" 2a7a919aa3f78c8458df2e745e2af798b87f0507ac9e65f3b8cd600a42af0654 /tmp/labels
python /solution/oracle.py
avb submit
