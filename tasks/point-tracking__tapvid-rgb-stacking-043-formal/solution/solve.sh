#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-043-formal.tar.gz" 7eaa679a3af6cb0c5cb76ff142c3823d0324ff9e80cfef977e00943de113c0aa /tmp/labels
python /solution/oracle.py
avb submit
