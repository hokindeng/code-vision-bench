#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu5_12-formal.tar.gz" 6274d38f834f7e3f9eeb745e2942d0e4a6be5351d588b001c1c367c93370c861 /tmp/labels
python /solution/oracle.py
avb submit
