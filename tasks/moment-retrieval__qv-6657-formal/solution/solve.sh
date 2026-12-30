#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-6657-formal.tar.gz" b4a9d13b98c632a95165d79f379261999e2fe7b662625503e97ddf67c0150b77 /tmp/labels
python /solution/oracle.py
avb submit
