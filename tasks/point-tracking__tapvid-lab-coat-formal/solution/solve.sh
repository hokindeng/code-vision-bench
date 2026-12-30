#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-lab-coat-formal.tar.gz" 101d04acc32fadf23c7ecb22391933e1c1322c74a9e8351c3ea35a0c397bf0a4 /tmp/labels
python /solution/oracle.py
avb submit
