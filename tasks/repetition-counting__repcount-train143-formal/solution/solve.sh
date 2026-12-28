#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-train143-formal.tar.gz" a39176c6abbdb6c853b56c9e33299e124977484ea1ea33f79fa8f36c97eb7964 /tmp/labels
python /solution/oracle.py
avb submit
