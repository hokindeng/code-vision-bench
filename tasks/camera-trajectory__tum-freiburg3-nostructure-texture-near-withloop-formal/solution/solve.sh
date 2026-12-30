#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-nostructure-texture-near-withloop-formal.tar.gz" 7d4ee189f393b676c04079d5a8d1e8e175273b8906c95356d35801d5f1012b7a /tmp/labels
python /solution/oracle.py
avb submit
