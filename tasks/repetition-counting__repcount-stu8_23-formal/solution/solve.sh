#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu8_23-formal.tar.gz" b47e9692fc3a80185b09ddcdc0143b33a194923cf6ff4f81819ce66a4c666d7e /tmp/labels
python /solution/oracle.py
avb submit
