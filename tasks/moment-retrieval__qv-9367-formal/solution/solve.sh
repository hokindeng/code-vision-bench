#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-9367-formal.tar.gz" 89e0cca7c049bc6ba8ceb5f4e2e762bba006a46d9aaf6cd36a855903f081bbd2 /tmp/labels
python /solution/oracle.py
avb submit
