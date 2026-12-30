#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-002-formal.tar.gz" b3a9db295f84c36a5d557ff32640bee2d9f01ebc06670d8d3bf1c969bac57322 /tmp/labels
python /solution/oracle.py
avb submit
