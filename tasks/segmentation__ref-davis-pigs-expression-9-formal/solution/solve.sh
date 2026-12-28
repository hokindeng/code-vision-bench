#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-pigs-expression-9-formal.tar.gz" 16c89f466c5e6722eab618a7e7bb123f26f63d2f127ef0ccf8fc04670a88aef2 /tmp/labels
python /solution/oracle.py
avb submit
