#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5480-formal.tar.gz" cb27b7fdf7a90ab72b80311478f368b60abeada6e265c6befb85bd2713cf5b53 /tmp/labels
python /solution/oracle.py
avb submit
