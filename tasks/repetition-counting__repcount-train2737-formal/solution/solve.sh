#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-train2737-formal.tar.gz" 782602cc9fb1ef5ae2d04f6742a93cd6b8fd9edff277fd079b79188f81d1f551 /tmp/labels
python /solution/oracle.py
avb submit
