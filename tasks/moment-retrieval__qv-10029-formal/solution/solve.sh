#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-10029-formal.tar.gz" f2b278616a7bdfe254e5545d881e686b566e8420f49e9a8e489126a129c02093 /tmp/labels
python /solution/oracle.py
avb submit
