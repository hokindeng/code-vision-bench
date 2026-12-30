#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-015-formal.tar.gz" b36c8aac12c76aa7e5d998d51dd84fee939d33aa5b85890b4dac13b11f99d157 /tmp/labels
python /solution/oracle.py
avb submit
