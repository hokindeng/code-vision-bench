#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-large-cabinet-formal.tar.gz" 99260850e851e8929a8f435a009d5b135be6444596baca872c11f12b7fa71270 /tmp/labels
python /solution/oracle.py
avb submit
