#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-judo-expression-6-formal.tar.gz" adb6481f86a684f49d35e3cad57b05933c0141f8f15a9038e6f04c1674fea8ed /tmp/labels
python /solution/oracle.py
avb submit
