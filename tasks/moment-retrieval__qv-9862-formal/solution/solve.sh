#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-9862-formal.tar.gz" d2d199b2e5e19122d5a7908bce0acb9e40489422d8a33c77652b7bfd3fe2efcc /tmp/labels
python /solution/oracle.py
avb submit
