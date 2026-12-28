#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu13_32-formal.tar.gz" 3489ae823de7ad3c4c1198d1427a3818b8819829e89c8dd90423ae4ef602a5f6 /tmp/labels
python /solution/oracle.py
avb submit
