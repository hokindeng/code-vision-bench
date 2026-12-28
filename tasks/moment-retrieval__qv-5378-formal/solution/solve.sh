#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5378-formal.tar.gz" a127a439476f24342f90f29fda3527edfbfee4c9d62e4ac6b7dccb12df9ee8be /tmp/labels
python /solution/oracle.py
avb submit
