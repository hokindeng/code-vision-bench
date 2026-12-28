#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-dog-expression-1-formal.tar.gz" 3a96736df0da23fa0daa88a21ad772ecd6333a49a407c2f559d547fee3d58144 /tmp/labels
python /solution/oracle.py
avb submit
