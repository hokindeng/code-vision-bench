#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-shaman-2-clean-formal.tar.gz" 03aa70dd6e946851af1e581562b08eb61ef33063e34e7999beb22f22a6ba6080 /tmp/labels
python /solution/oracle.py
avb submit
