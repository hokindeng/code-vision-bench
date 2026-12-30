#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3397-formal.tar.gz" 63b455dedf37c107435b18432323787898253867dac757000f0e4c42142459b0 /tmp/labels
python /solution/oracle.py
avb submit
