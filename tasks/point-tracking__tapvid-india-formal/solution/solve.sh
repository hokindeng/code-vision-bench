#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-india-formal.tar.gz" 8c113185aa6fb69dfa5324d470d4185012b8a9fd04c4db27b89499501aab5524 /tmp/labels
python /solution/oracle.py
avb submit
