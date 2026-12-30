#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/depth/bonn-balloon2-formal.tar.gz" 222eabfad5854606fd4dcc1bdea9914d1cea283327408a1dfac2090e78ef2884 /tmp/labels
python /solution/oracle.py
avb submit
