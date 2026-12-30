#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-bmx-trees-expression-2-formal.tar.gz" 9f379cf1b6ab966c4367193ad405c6e20c66c98f74d5fc928aaeed5dcb6371d1 /tmp/labels
python /solution/oracle.py
avb submit
