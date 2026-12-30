#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu3_15-formal.tar.gz" 4bf00725a55988dcaa63eb9fae413d4ccabc15bca4f91f03ec1bdfe47549b68c /tmp/labels
python /solution/oracle.py
avb submit
