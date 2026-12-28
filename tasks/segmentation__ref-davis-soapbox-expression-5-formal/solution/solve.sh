#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-soapbox-expression-5-formal.tar.gz" fd19ad9408351eb1c5d91d777e03215e650e4f1db3be7ce1cb16cf3fbcf5eb53 /tmp/labels
python /solution/oracle.py
avb submit
