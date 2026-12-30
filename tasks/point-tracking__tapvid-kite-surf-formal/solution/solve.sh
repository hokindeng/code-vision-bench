#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-kite-surf-formal.tar.gz" 728b3681166acdadd9d9395a0dc56e94ab2e12d62126ce9d265049b094428544 /tmp/labels
python /solution/oracle.py
avb submit
