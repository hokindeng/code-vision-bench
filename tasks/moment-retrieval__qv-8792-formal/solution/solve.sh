#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-8792-formal.tar.gz" fda355e119d56469569792252e4d7bc69c8f355599d05147b941834a7f4dd944 /tmp/labels
python /solution/oracle.py
avb submit
