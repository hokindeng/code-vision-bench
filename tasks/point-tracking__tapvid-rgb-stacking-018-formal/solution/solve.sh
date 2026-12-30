#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-018-formal.tar.gz" b43f36d1077b7be3e999f4f1f4259f272c71a89c519689cfec1044cf98112282 /tmp/labels
python /solution/oracle.py
avb submit
