#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-car-roundabout-expression-1-formal.tar.gz" 9ede4c801a39b184006e0a987f10a5a34b1ca184c7b6f835f8c11600cad07ff7 /tmp/labels
python /solution/oracle.py
avb submit
