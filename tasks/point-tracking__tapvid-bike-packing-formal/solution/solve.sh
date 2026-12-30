#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-bike-packing-formal.tar.gz" 039506145d50c3b7d7681dfca52fbce19c1c2f0f61d75c7636efc41a2b322690 /tmp/labels
python /solution/oracle.py
avb submit
