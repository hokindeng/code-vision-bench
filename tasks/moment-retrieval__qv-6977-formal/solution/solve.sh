#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-6977-formal.tar.gz" 7710eadd18ee644100a4132ac505c215ccf591f3fe4fb0b59259b81ccd7bce14 /tmp/labels
python /solution/oracle.py
avb submit
