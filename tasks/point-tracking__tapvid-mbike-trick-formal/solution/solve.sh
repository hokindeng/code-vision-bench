#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-mbike-trick-formal.tar.gz" d596ec2dcbf8db241b2d50819cb2f40f80a74ae4fc1617d8e876d88083726f02 /tmp/labels
python /solution/oracle.py
avb submit
