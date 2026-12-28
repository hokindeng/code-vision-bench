#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-blackswan-expression-3-formal.tar.gz" 06d920f8205bb4bd0836bf0503f38907fe881939f859ef0b5bba76e205d654cd /tmp/labels
python /solution/oracle.py
avb submit
