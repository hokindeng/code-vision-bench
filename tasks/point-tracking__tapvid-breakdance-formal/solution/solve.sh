#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-breakdance-formal.tar.gz" 90f7bd78cdf78aee702aa38d03bce3b93a87d03563cd9f5934069a42eea361ff /tmp/labels
python /solution/oracle.py
avb submit
