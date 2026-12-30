#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-lab-coat-expression-8-formal.tar.gz" 2e58ff1ec106235ed6ec41361a4190a3ecb531788fe257ec67ac4daeebb99f08 /tmp/labels
python /solution/oracle.py
avb submit
