#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu1_27-formal.tar.gz" 19ada010c3605fd145184cc04febeff06ccff31b6a72d7125e6ef4eb55a08862 /tmp/labels
python /solution/oracle.py
avb submit
