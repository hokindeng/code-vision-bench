#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-dance-twirl-expression-0-formal.tar.gz" dfabc3630e5f9854614a86eb46022374ee018f88fb396bf25f9ce1a38ea5d590 /tmp/labels
python /solution/oracle.py
avb submit
