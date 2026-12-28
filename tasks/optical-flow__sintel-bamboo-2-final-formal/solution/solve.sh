#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-bamboo-2-final-formal.tar.gz" ba677d53dbd10991d0f6fa440bcaee10d5528179749be6275cad8a6809c6c62d /tmp/labels
python /solution/oracle.py
avb submit
