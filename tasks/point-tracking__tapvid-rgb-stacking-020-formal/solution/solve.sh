#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-020-formal.tar.gz" 0fcb0967bbb90260b245f6b181ce489d4c8303f858239c9778bf6e4867937dc2 /tmp/labels
python /solution/oracle.py
avb submit
