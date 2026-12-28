#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-017-formal.tar.gz" 8528fcfd033d315e14e994e3366caf25ebebb2ea82e6f87f76f943c943819bcb /tmp/labels
python /solution/oracle.py
avb submit
