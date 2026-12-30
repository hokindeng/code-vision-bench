#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/depth/bonn-person-tracking-formal.tar.gz" 629b6b804b280590d35a6fd94bf08c48d5b0a7d64bebd1a93a0fec55790fcd8c /tmp/labels
python /solution/oracle.py
avb submit
