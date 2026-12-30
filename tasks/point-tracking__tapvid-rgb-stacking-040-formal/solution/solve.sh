#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-040-formal.tar.gz" d6a9a7e14f2b8c7e9a7514843de69f2b6e995297ec0ad2d0358379b3929a0260 /tmp/labels
python /solution/oracle.py
avb submit
