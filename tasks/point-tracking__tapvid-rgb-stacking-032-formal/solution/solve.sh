#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-032-formal.tar.gz" 7cf3d909e276e8a552ee0a53d533b69502d379e57536e56cb263500ba7193f6b /tmp/labels
python /solution/oracle.py
avb submit
