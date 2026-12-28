#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu1_30-formal.tar.gz" 08fd569e10d094420a74966ff0be410060028b4cc0e5b75cd1d8f3506bf1a168 /tmp/labels
python /solution/oracle.py
avb submit
