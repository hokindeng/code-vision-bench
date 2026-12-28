#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-shaman-2-final-formal.tar.gz" 03d7ffbb9cfd553d033c8f4f2e352f2b982f97483df88d3ed67fc690fe4b6603 /tmp/labels
python /solution/oracle.py
avb submit
