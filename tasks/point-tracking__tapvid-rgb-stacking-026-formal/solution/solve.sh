#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-026-formal.tar.gz" b064f3fed26b8ecef9bf8f7afc12069dd1e078e6d02467397e35d6267444499d /tmp/labels
python /solution/oracle.py
avb submit
