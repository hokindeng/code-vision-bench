#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3773-formal.tar.gz" 45c5497fbb0e3ea4c265e7665c8fe01f5ddfb3fe76812d70339fca44edea158e /tmp/labels
python /solution/oracle.py
avb submit
