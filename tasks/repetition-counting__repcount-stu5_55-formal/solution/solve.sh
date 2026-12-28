#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu5_55-formal.tar.gz" 9ede101434825c47fbda9d1ae8c89b8d7e57e1d7453e7ac091907e5e87b705f7 /tmp/labels
python /solution/oracle.py
avb submit
