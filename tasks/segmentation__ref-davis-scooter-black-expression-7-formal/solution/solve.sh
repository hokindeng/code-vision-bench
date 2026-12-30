#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-scooter-black-expression-7-formal.tar.gz" f205ec97d927ea4ae6c8767bd67e7ae18c8f7f71fa9923b39b7a163849958884 /tmp/labels
python /solution/oracle.py
avb submit
