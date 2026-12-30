#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/depth/bonn-moving-obstructing-box2-formal.tar.gz" b166dcc4956d5331f90c236004573eb050d863ef2075918eebd09be85c7536bb /tmp/labels
python /solution/oracle.py
avb submit
