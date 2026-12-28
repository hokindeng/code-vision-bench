#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-motocross-jump-formal.tar.gz" 2782be8e6da76b21fbb6d61b955b4148920699dfeed0f74916a78905e11a4e1c /tmp/labels
python /solution/oracle.py
avb submit
