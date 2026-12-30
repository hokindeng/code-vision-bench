#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-soapbox-formal.tar.gz" db4c6ce0f0090e3d6a1405bf64f74ffcb64f19952308b854e213add19b5aebce /tmp/labels
python /solution/oracle.py
avb submit
