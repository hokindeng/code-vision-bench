#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/depth/bonn-moving-nonobstructing-box-formal.tar.gz" a0645fa3f0fc78e6b0d5fec43179c0efeb42d3c794223a800ce2bbc7543e9021 /tmp/labels
python /solution/oracle.py
avb submit
