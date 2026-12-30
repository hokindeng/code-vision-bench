#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-bamboo-2-clean-formal.tar.gz" 055a36170ca550de657803dcff973da0fa94394f3e869a2f367a555304a284a1 /tmp/labels
python /solution/oracle.py
avb submit
