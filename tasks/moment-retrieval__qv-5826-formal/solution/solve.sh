#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5826-formal.tar.gz" 1ea5d26002d1b3afb55cd3255b0363c0022e563f294b30a2c401a9dc8c4bcf4c /tmp/labels
python /solution/oracle.py
avb submit
