#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-029-formal.tar.gz" 2a9cf607cee16aae58e3b096fa1a0a874667020fcfbba0d92fc29fb0c2b01d7f /tmp/labels
python /solution/oracle.py
avb submit
