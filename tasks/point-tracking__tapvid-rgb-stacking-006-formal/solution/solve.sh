#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-006-formal.tar.gz" ed7bded7e457d61beae031635c4e5daa4dd0e1a632ae6b172dd41b4eee61f384 /tmp/labels
python /solution/oracle.py
avb submit
