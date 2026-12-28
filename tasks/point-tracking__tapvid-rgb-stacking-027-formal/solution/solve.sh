#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-027-formal.tar.gz" 1458ec0701ea282d0ce1732c1e865bc551a3c97a49d6bf8a4079f085be0c2d42 /tmp/labels
python /solution/oracle.py
avb submit
