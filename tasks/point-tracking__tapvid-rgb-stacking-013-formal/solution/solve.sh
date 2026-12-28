#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-013-formal.tar.gz" b7eaf13f08db467e45670cfaa5ef74e2b6700016842fb159206ea23c4718f428 /tmp/labels
python /solution/oracle.py
avb submit
