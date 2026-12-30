#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3857-formal.tar.gz" e8229387668072397efe1742c4adea3157d237ad09f0300d9a2aa835812c150b /tmp/labels
python /solution/oracle.py
avb submit
