#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5926-formal.tar.gz" 2d85706c2b98b093129567f846272a5e045f5fcecd18f9c170fb57000824fe09 /tmp/labels
python /solution/oracle.py
avb submit
