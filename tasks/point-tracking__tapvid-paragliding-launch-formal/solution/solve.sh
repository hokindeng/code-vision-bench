#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-paragliding-launch-formal.tar.gz" 94e70beeaf280423a8372acbba9d38c5ec8a5696892a9fb7c700180161cc35e5 /tmp/labels
python /solution/oracle.py
avb submit
