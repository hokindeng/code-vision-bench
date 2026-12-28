#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-023-formal.tar.gz" 37d04a1d848efe89c305e4110ddc9f92a5f4fb4eb778f968360d67e8850fb2a9 /tmp/labels
python /solution/oracle.py
avb submit
