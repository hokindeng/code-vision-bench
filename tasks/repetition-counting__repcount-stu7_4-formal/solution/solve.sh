#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu7_4-formal.tar.gz" 4f73f527c935544ccb93072fef69de71d76e31088066d8091f9dfbd50ac1f55b /tmp/labels
python /solution/oracle.py
avb submit
