#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-alley-2-final-formal.tar.gz" dc5a0c935baf886588104fe2e746a41a8b123d70e91afa3f7065e265a39b461d /tmp/labels
python /solution/oracle.py
avb submit
