#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu4_12-formal.tar.gz" 8812d5bd3c0e9586a1f72511256b1d9e4125db66fb5d7b566ab34c8bc0c196ee /tmp/labels
python /solution/oracle.py
avb submit
