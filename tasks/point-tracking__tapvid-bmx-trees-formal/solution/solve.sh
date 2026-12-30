#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-bmx-trees-formal.tar.gz" c8d2ce2992dd1723e5ee59af9a895c47e6d2bac93998efd5032fee43e80c8806 /tmp/labels
python /solution/oracle.py
avb submit
