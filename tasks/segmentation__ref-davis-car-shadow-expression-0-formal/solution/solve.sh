#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-car-shadow-expression-0-formal.tar.gz" d5a2c2842e7f34abcc3056799aa71746d49c0cfc61c62e1e3d5062ec104276bb /tmp/labels
python /solution/oracle.py
avb submit
