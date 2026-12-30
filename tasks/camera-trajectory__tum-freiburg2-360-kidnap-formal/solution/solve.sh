#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg2-360-kidnap-formal.tar.gz" 7ca248045f2101051934557904402099bd4ca6df008f40ba7b7817240b6aa953 /tmp/labels
python /solution/oracle.py
avb submit
