#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-8152-formal.tar.gz" 6fed1dfb9f5b56dcb25732656fbf33d0fb45b024524027a40bc6d0b83f79ac5b /tmp/labels
python /solution/oracle.py
avb submit
