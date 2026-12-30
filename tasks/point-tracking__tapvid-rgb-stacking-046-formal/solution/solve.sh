#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-046-formal.tar.gz" 14245fb3fc5bdf0bc887adb7342c59b06faef40d4c1fca9c20727e340d5dccd9 /tmp/labels
python /solution/oracle.py
avb submit
