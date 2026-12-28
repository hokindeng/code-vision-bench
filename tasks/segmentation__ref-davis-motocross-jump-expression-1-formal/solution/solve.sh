#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-motocross-jump-expression-1-formal.tar.gz" 16c2d622cfc30e3edfe7274cf1e7282a16f31b6658084c284c354c7f8448b069 /tmp/labels
python /solution/oracle.py
avb submit
