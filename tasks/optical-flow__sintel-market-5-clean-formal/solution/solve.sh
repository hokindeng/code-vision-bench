#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-market-5-clean-formal.tar.gz" 1635f5931776c93d7e0fe4a186a38b580942448588221d942872ec8e8f8b0066 /tmp/labels
python /solution/oracle.py
avb submit
