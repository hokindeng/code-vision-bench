#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu9_57-formal.tar.gz" 9543f81ac780fd1f8dd7ccf08dc80f1f93d00becc1bfb83231b042151e6e1153 /tmp/labels
python /solution/oracle.py
avb submit
