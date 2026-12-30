#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-cows-expression-1-formal.tar.gz" 1e2b34fa88ac6e9a3c3c40fb1fcb8bf18caff8b37ef30a3d1e6e6eaf2ead33ac /tmp/labels
python /solution/oracle.py
avb submit
