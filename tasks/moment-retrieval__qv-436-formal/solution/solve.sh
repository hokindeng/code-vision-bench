#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-436-formal.tar.gz" 7360e0d65a0e9d7591997e8a7c26ad6de9041938b9b0212563761a031a65afe7 /tmp/labels
python /solution/oracle.py
avb submit
