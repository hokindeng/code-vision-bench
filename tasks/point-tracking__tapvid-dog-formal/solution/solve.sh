#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-dog-formal.tar.gz" b5f2eab27ec90179a9945561257a63fac9c5a488180abd5ef513eb44b24cca39 /tmp/labels
python /solution/oracle.py
avb submit
