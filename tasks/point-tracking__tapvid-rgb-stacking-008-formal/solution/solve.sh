#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-008-formal.tar.gz" ce2513853c5dfb60adf15b0a846745c69f765409ff977811fc3d006610b0294a /tmp/labels
python /solution/oracle.py
avb submit
