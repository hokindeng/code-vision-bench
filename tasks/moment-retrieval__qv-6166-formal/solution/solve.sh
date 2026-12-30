#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-6166-formal.tar.gz" 47b716d8398ad0e8274036ec123a13b6f847165f002e6d013591b3344dfbc201 /tmp/labels
python /solution/oracle.py
avb submit
