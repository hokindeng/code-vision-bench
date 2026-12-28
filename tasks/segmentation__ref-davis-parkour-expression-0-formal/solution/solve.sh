#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-parkour-expression-0-formal.tar.gz" c50d50806f5e6f09663c3c75a5f1f107ff34e4219fe89c657070b5ea79e2cf07 /tmp/labels
python /solution/oracle.py
avb submit
