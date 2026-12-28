#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-bandage-2-clean-formal.tar.gz" e03f83900f8a176bcff91e1fdad4935813e4af9b070dfc3ed2922e49a2024dc8 /tmp/labels
python /solution/oracle.py
avb submit
