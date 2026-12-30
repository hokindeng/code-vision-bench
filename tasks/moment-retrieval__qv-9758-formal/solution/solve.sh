#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-9758-formal.tar.gz" 1a3a7058a6168e742a44ae3d09052a1f602ed156651bd2617d6335253c64621e /tmp/labels
python /solution/oracle.py
avb submit
