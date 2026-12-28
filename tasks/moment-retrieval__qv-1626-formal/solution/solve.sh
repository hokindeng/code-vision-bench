#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1626-formal.tar.gz" a813406a721c1a64523f23377171cd8fdbdeae08bb006eaf2f4886bdd74d5c7f /tmp/labels
python /solution/oracle.py
avb submit
