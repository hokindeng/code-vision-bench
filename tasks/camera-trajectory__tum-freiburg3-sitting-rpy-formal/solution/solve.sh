#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-sitting-rpy-formal.tar.gz" 79cb06718883e682c7e00aaa8c5d25289dc0a4c5182597277276e01ffba6aafa /tmp/labels
python /solution/oracle.py
avb submit
