#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-4309-formal.tar.gz" 713a17ec5fa589d8db3e8e960b604b5c47ef1c0dd380529259f21a9e55888173 /tmp/labels
python /solution/oracle.py
avb submit
