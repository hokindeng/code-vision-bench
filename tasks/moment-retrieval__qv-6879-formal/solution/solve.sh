#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-6879-formal.tar.gz" fbfaf37822f21884990ac737c46bd6396583d2219b870ee995f20bea270bc4af /tmp/labels
python /solution/oracle.py
avb submit
