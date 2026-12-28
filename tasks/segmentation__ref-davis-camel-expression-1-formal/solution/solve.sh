#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-camel-expression-1-formal.tar.gz" 22a7edfd492a8b784b574c77201dd599fed6332e73ed97ba1adc2b548f41fde4 /tmp/labels
python /solution/oracle.py
avb submit
