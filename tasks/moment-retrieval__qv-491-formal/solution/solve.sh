#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-491-formal.tar.gz" 5bd78b64b34e027d4dd7f6482e9e7203bfb76c1011c81044084e2f053a597071 /tmp/labels
python /solution/oracle.py
avb submit
