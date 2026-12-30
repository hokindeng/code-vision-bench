#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-car-roundabout-formal.tar.gz" e6a1df3ff0ed94626638be90512a4fdadede6b57ba34e1b4b179e0c679d38e50 /tmp/labels
python /solution/oracle.py
avb submit
