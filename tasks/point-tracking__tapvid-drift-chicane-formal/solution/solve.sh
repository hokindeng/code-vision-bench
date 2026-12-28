#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-drift-chicane-formal.tar.gz" 29befaa6c458155b2bcd31346a0ce7aa43d9d0d8b07d87839cd6f1134a41c943 /tmp/labels
python /solution/oracle.py
avb submit
