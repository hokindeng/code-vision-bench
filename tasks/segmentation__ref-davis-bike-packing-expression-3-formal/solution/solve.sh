#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-bike-packing-expression-3-formal.tar.gz" f3051eb1a51d18d94e5e7febbd1b8f1abae0cbf35aed5d6ad0b8007c12225437 /tmp/labels
python /solution/oracle.py
avb submit
