#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu10_19-formal.tar.gz" ea00d84aa8ea29ad86318d0b2de11d5331c61eb0a355e062c1820cbe50d35aee /tmp/labels
python /solution/oracle.py
avb submit
