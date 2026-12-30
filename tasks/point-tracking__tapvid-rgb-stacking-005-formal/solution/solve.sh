#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-005-formal.tar.gz" 7e40421bb4fd31cac1f56b2d34816ab4df9c86d0adb7a64665af6116669e2a57 /tmp/labels
python /solution/oracle.py
avb submit
