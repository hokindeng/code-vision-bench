#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-6411-formal.tar.gz" e3f2928847ec15dcac04d36a289cf9bb74ea9e1cb6e4a6de18b6a4d17b335c3c /tmp/labels
python /solution/oracle.py
avb submit
