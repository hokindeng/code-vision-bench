#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1982-formal.tar.gz" ade8ba469eb230c44d4166eaf835ab5e56094b3ed43d64e0ac0d67eb46ddc389 /tmp/labels
python /solution/oracle.py
avb submit
