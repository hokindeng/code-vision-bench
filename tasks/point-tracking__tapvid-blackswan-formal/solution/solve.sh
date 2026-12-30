#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-blackswan-formal.tar.gz" 03cd2abcaf3ad866e10ddf642ab363923aec61449c960cfc7d13bb250d2d30b2 /tmp/labels
python /solution/oracle.py
avb submit
