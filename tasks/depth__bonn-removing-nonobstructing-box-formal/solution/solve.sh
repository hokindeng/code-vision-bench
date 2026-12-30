#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/depth/bonn-removing-nonobstructing-box-formal.tar.gz" 222a8245acae6720274806d2aaff279b749cbdb4adf492fa69334ec381763612 /tmp/labels
python /solution/oracle.py
avb submit
