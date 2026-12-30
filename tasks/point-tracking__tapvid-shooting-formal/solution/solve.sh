#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-shooting-formal.tar.gz" f3102225842d7b8f80bf5ff52d90c649cdd2a324700fd3e20f316a929f892d9c /tmp/labels
python /solution/oracle.py
avb submit
