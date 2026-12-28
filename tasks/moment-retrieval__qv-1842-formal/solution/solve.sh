#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1842-formal.tar.gz" f807e13854c5a8aef5881f6f29773bb3cc9d8bd825d5ca01bbbdd239c452f8b6 /tmp/labels
python /solution/oracle.py
avb submit
