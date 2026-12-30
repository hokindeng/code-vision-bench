#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-bandage-2-final-formal.tar.gz" ac58af14cc11ce7980aa41003d8fa4696038118d3dba9b8516333559d889e726 /tmp/labels
python /solution/oracle.py
avb submit
