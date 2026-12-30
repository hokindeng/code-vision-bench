#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3042-formal.tar.gz" edf75a8712dad589bac566f1df8f6c4c4720e31322a9f59ce29df203b0806b87 /tmp/labels
python /solution/oracle.py
avb submit
