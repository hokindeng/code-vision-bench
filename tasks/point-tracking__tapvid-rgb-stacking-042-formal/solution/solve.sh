#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/point-tracking/tapvid-rgb-stacking-042-formal.tar.gz" ac51bd150ab18d287cba5915a7e030f0ca5cd3706e98ec42b66ba74170b88bbb /tmp/labels
python /solution/oracle.py
avb submit
