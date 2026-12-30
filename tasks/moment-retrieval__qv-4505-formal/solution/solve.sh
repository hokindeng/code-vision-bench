#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-4505-formal.tar.gz" 4685a38b41ec808f224621896221b5631b614cc93d3485e923afcc370e7d839c /tmp/labels
python /solution/oracle.py
avb submit
