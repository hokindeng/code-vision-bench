#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-mbike-trick-expression-7-formal.tar.gz" 533124e98de19205793cca6932e9dcda3dbfe6161a4a8f7b0f9d217b7666b1b7 /tmp/labels
python /solution/oracle.py
avb submit
