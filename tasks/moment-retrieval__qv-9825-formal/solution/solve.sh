#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-9825-formal.tar.gz" 5f21994e3839f59082ee590cbeb4f05447b08d07c7ff6fde9646d70a0c271e0a /tmp/labels
python /solution/oracle.py
avb submit
