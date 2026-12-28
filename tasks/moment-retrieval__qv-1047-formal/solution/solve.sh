#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1047-formal.tar.gz" ee0befb9dc9884a5ce48091f52e0ce7fb8992fa522bfa589ca4edeb85b85b381 /tmp/labels
python /solution/oracle.py
avb submit
