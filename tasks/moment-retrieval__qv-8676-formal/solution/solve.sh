#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-8676-formal.tar.gz" 6c3398a45df9509bb3d70276a967b94dc304b179c844559d66e3afba73a560f5 /tmp/labels
python /solution/oracle.py
avb submit
