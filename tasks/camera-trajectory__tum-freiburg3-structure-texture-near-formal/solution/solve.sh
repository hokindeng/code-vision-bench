#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-structure-texture-near-formal.tar.gz" e937cda0e63014fa64b427b830c363f4c681a7bcc90b138231f0735e2a4454ef /tmp/labels
python /solution/oracle.py
avb submit
