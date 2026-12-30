#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-041-formal.tar.gz" b71f890594cd27796296a8888d5e211069ff4b5dfd5536e8f330314bb5de5161 /tmp/labels
python /solution/oracle.py
avb submit
