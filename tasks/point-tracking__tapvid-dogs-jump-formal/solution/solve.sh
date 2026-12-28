#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-dogs-jump-formal.tar.gz" 2e9b60a0869e92182626f23aec7e828e072c7727733a5b97d39e9c985f21bec2 /tmp/labels
python /solution/oracle.py
avb submit
