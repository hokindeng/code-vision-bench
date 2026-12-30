#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-9026-formal.tar.gz" 59b1e7f2135261aac2df989407b13592e81c0b568c67c36f1ef21282033faef1 /tmp/labels
python /solution/oracle.py
avb submit
