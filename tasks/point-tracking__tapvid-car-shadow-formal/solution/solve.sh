#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-car-shadow-formal.tar.gz" c7c8966e557c9b061b8a70b5bd04de13d6438f412579fbaad9b2635ac46f000b /tmp/labels
python /solution/oracle.py
avb submit
