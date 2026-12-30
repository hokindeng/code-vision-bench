#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-test1454-formal.tar.gz" ef1aeba60c2905df2259231c7d7e0c7c561179fc5df73719fb614fc70c48b019 /tmp/labels
python /solution/oracle.py
avb submit
