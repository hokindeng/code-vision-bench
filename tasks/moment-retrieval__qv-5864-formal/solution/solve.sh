#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5864-formal.tar.gz" 00f7d1e0c84040f3c044a5065b2b7e744c01e9b4dbc6d4d01e238efbe2521ae2 /tmp/labels
python /solution/oracle.py
avb submit
