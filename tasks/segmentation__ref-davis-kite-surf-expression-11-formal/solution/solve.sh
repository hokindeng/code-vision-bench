#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-kite-surf-expression-11-formal.tar.gz" 3941bdbf0436290b5d813587bef5b76cca4b32f7bcb530d06e781105f5b3c09f /tmp/labels
python /solution/oracle.py
avb submit
