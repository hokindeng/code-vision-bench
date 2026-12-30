#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/segmentation/ref-davis-drift-straight-expression-1-formal.tar.gz" 1fdf4e9f06d24d769bb44a9b8e574c124ac55663c9d5e1c9befa32e40dbcb818 /tmp/labels
python /solution/oracle.py
avb submit
