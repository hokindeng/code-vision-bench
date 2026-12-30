#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-scooter-black-formal.tar.gz" 0e9dd813f1e522fceb3863828e2f03ae7dbaea45c71f5a2ac6612e2714e137af /tmp/labels
python /solution/oracle.py
avb submit
