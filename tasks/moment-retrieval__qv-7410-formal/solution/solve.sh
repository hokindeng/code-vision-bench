#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-7410-formal.tar.gz" 7b088358ab90c93fe79995c33bd8bc5a5270fa5bb2b9d7fe2122f14beff98360 /tmp/labels
python /solution/oracle.py
avb submit
