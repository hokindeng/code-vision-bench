#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-drift-chicane-expression-0-formal.tar.gz" 076b0a73f4c1f941e552227c248c87c52241e02856692d0ec5dc8da2f53d5d6b /tmp/labels
python /solution/oracle.py
avb submit
