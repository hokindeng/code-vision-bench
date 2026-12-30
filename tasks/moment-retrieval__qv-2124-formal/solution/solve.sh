#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-2124-formal.tar.gz" 74a7d87906c492940c3ec087e807eca0dd4df033fa184161786b0d4a13f4dcf0 /tmp/labels
python /solution/oracle.py
avb submit
