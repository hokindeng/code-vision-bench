#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu2_5-formal.tar.gz" c94ca80eb88c2595610a68add9b3f8871520a12f0d2590025af2ec5eb3408cda /tmp/labels
python /solution/oracle.py
avb submit
