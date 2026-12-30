#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu3_57-formal.tar.gz" 9e37b9e3247bfa7853110d479e3fea4d335a1286f9899c8decaf38c7312339a5 /tmp/labels
python /solution/oracle.py
avb submit
