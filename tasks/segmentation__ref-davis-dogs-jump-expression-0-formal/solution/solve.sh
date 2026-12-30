#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-dogs-jump-expression-0-formal.tar.gz" e755f5425bb30465e0bd5c3c22dcb5c1b97a67401343eea04a31336dabc71247 /tmp/labels
python /solution/oracle.py
avb submit
