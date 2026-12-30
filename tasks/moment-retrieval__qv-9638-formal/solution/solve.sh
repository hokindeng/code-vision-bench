#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-9638-formal.tar.gz" 09c233ebb2c0fe03b693e6db580ed7297ef68614005490de001d2add321f4824 /tmp/labels
python /solution/oracle.py
avb submit
