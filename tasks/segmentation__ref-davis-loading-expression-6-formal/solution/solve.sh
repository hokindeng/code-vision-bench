#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-loading-expression-6-formal.tar.gz" 1cd16f3c2446bffff74c5bef4625c73e9f6dcb7f45855ebf081339aaab5f2be6 /tmp/labels
python /solution/oracle.py
avb submit
