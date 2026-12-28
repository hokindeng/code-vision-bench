#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/depth/bonn-balloon-tracking2-formal.tar.gz" 3b9eeb2058b4c242074b8b6e012557994d0c3c527e4baf44cddfc6d713cc20c8 /tmp/labels
python /solution/oracle.py
avb submit
