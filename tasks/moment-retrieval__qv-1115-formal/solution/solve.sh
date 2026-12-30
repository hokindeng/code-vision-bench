#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1115-formal.tar.gz" f6978e8e67fc6ce8e36ddeea2f3d73be9afd118b7861c3b7413d170f3380d550 /tmp/labels
python /solution/oracle.py
avb submit
