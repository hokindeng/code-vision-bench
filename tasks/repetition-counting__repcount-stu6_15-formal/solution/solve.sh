#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu6_15-formal.tar.gz" c94cd8c034f0ffc6fad0fcd43a829441f4ac7f6950f25d7df7dff250d4e12797 /tmp/labels
python /solution/oracle.py
avb submit
