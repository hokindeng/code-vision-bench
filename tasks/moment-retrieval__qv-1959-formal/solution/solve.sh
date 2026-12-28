#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1959-formal.tar.gz" 3b1a53a18f3baaf00332b0e73e7c5ff4aa7bf1a28ee9531aa91dcfa75b3adfb4 /tmp/labels
python /solution/oracle.py
avb submit
