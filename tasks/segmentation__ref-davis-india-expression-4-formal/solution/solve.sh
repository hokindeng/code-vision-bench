#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-india-expression-4-formal.tar.gz" 39c719dec47daca2dc2204002f61cbf5204bd8134833b58a31e7cb5f2cb4e72a /tmp/labels
python /solution/oracle.py
avb submit
