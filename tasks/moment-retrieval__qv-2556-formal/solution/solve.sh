#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-2556-formal.tar.gz" 9bde9c83dbb1f7d77248460093802b7cd284b10c0087a758cca26e3a5a2213e2 /tmp/labels
python /solution/oracle.py
avb submit
