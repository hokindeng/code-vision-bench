#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-dance-twirl-formal.tar.gz" 60df52ec5243f4cd365c7098dbb07e6a7b9f31970f7bd4c34a0b11b25badd890 /tmp/labels
python /solution/oracle.py
avb submit
