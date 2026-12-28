#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-cave-4-clean-formal.tar.gz" 350cb2378dcb44340e1c52030b0f5523742e88f19d71291d9fa6a02827cdb57c /tmp/labels
python /solution/oracle.py
avb submit
