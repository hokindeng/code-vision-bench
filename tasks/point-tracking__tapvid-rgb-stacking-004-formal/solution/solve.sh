#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-004-formal.tar.gz" 2f891c558ab53e024229b67b9c8b89f120dee572b3a82eaf4a63f7e598030fde /tmp/labels
python /solution/oracle.py
avb submit
