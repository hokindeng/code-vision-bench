#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-038-formal.tar.gz" a8365d1caf4da6970440d94f8145179fcd896e38100aae8f67eb7930e0463251 /tmp/labels
python /solution/oracle.py
avb submit
