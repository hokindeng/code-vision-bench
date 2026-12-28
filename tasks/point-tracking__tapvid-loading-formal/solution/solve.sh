#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-loading-formal.tar.gz" ff3da043f1992bcd8e39586e0f78d0eb8d8edd723021169bc2ab0deef499c498 /tmp/labels
python /solution/oracle.py
avb submit
