#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-gold-fish-expression-13-formal.tar.gz" 9c3efe0d1de789eb7e1933b872299255a05a3f2759dfc8b522825670be55e22c /tmp/labels
python /solution/oracle.py
avb submit
