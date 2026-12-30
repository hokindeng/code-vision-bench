#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-6448-formal.tar.gz" 22b700eeb716a5d8e3306432e844373c15fd525ad35adec1af08732e3a46d945 /tmp/labels
python /solution/oracle.py
avb submit
