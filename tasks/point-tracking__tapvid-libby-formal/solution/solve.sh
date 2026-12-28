#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-libby-formal.tar.gz" 77f9ee6faea24f242ce73a1cf142954464f3a496902f4a4549100d228a78befc /tmp/labels
python /solution/oracle.py
avb submit
