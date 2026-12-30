#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-judo-formal.tar.gz" 0128e01405ec0e6fd10b3d4b6648242a434bf845b4ac24452f6b37fa3a5fb3cc /tmp/labels
python /solution/oracle.py
avb submit
