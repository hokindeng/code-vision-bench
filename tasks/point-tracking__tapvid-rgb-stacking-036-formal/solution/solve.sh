#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-036-formal.tar.gz" cbcfea311730b42913f5433bba040e4592fbe3a8a6140a4cc1928f7f9a5e2e40 /tmp/labels
python /solution/oracle.py
avb submit
