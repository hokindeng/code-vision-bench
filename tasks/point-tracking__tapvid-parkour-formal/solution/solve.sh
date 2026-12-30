#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-parkour-formal.tar.gz" 5dd107472008055f5f78b9e7546d827bf78db50d753c50515c38c0d2695b1f0b /tmp/labels
python /solution/oracle.py
avb submit
