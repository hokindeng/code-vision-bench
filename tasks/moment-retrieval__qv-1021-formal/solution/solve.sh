#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1021-formal.tar.gz" 32175a6adbb3ab1a3355d8ad3fa339aefa83b094bf055e82f6063c2fe690d3e9 /tmp/labels
python /solution/oracle.py
avb submit
