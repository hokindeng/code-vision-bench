#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-2323-formal.tar.gz" 8040656bcd7f382ddfad13eb61a255089160f41ebc5dfab03d79990264524c4e /tmp/labels
python /solution/oracle.py
avb submit
