#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-goat-expression-1-formal.tar.gz" a645ec104c63c99a373d6a31f79dccf8d8998cd810f3e1fd6387235c19dc5f23 /tmp/labels
python /solution/oracle.py
avb submit
