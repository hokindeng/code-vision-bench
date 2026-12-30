#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu2_39-formal.tar.gz" 35a048b4be7bc858ec6b8dfdc191341e88e8a6dbcc28999211d8e515ae43ccde /tmp/labels
python /solution/oracle.py
avb submit
