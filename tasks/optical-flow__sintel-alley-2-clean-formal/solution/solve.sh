#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/optical-flow/sintel-alley-2-clean-formal.tar.gz" 819fee79fa00e6e569d397d539c3124ae0204c3eeaad4ba3f97a4eae041a8d0f /tmp/labels
python /solution/oracle.py
avb submit
