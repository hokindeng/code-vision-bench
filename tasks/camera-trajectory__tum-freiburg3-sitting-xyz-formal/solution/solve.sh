#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-sitting-xyz-formal.tar.gz" 208334afb4d306d8daaf3ca0ebc316da01be00e303950cf6293cb8e240266028 /tmp/labels
python /solution/oracle.py
avb submit
