#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-walking-xyz-formal.tar.gz" 0de73a9283f9f8b7801c59124f6bd12dc4655ee2cc5915a1f9b3e8e3a97ebabd /tmp/labels
python /solution/oracle.py
avb submit
