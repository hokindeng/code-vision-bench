#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-paragliding-launch-expression-6-formal.tar.gz" 438b9ab14f0a62182c9c71cb0e1a4b424ac912b73b832f54d97507a4a54a03f8 /tmp/labels
python /solution/oracle.py
avb submit
