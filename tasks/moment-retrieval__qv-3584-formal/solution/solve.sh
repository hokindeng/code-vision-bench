#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3584-formal.tar.gz" 0c0075a54a8aca53925f9e02c7b24c6bcfd4636ba790b19684ad02dbf9fe14c2 /tmp/labels
python /solution/oracle.py
avb submit
