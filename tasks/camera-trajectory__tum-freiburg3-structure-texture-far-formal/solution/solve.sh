#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-structure-texture-far-formal.tar.gz" 8c356687d4930b366bacb8e2e6ab1c291853a2249ffb218893f35c41fb4a6daf /tmp/labels
python /solution/oracle.py
avb submit
