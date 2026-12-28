#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-010-formal.tar.gz" 93b7b96655c2e77430f9b6f66716cbd0eb0b443c3e213c1c7d2c2f5b64810651 /tmp/labels
python /solution/oracle.py
avb submit
