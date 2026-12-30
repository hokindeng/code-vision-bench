#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu4_69-formal.tar.gz" 8d24d76eb20fc4f84462e489649252fa3fcbbdc689765af6b844b4c28642f552 /tmp/labels
python /solution/oracle.py
avb submit
