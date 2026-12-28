#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-019-formal.tar.gz" ecb261cc11854cfae6d2cdd54945876aba1f131d8bdc29dcd04b7cb3727393be /tmp/labels
python /solution/oracle.py
avb submit
