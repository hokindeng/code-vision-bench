#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu8_71-formal.tar.gz" 4a0e52a8ba52a50523fc642df4a5cea439404516d02c6e124a52459909804846 /tmp/labels
python /solution/oracle.py
avb submit
