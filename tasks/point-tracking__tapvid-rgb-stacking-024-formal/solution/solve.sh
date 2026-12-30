#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-024-formal.tar.gz" 52d1fd1331581ed87b3b08e4579411a0d227217fecd22707e6d763c7bd4d87d5 /tmp/labels
python /solution/oracle.py
avb submit
