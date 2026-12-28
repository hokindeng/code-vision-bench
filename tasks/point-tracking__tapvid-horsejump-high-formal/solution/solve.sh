#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-horsejump-high-formal.tar.gz" 66c0c7b5c7f899eb9cd850261d3f3c048634ac8b5cebddd216bbfd58b2ee447a /tmp/labels
python /solution/oracle.py
avb submit
