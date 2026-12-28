#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu7_10-formal.tar.gz" 9e2cf0fbd9ddf822e01df13b39926e5090e5897292959366a6a6896b3c8fe956 /tmp/labels
python /solution/oracle.py
avb submit
