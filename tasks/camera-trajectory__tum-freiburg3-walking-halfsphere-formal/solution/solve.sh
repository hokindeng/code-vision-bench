#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-walking-halfsphere-formal.tar.gz" 4d2cfb3551c1a035cc50ede7e8ac6d0ed79477625814d9ccd88e7729cefa74e4 /tmp/labels
python /solution/oracle.py
avb submit
