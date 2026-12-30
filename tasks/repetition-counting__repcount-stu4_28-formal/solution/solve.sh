#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu4_28-formal.tar.gz" 9d4c97a6f604623a069f296e7c0f68dd6fed8ce9ee03876dfc2ad6aea54bf003 /tmp/labels
python /solution/oracle.py
avb submit
