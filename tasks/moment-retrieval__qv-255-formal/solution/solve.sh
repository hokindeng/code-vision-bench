#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-255-formal.tar.gz" 558a7c01a4116b8cfd0e48c2a41e77321451621ee24b189dd3d7192718206578 /tmp/labels
python /solution/oracle.py
avb submit
