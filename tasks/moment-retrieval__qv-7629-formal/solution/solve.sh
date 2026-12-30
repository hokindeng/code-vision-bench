#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-7629-formal.tar.gz" f19b11859f925478b2b6cafc6b6c63579c56a46973d810b41cdfa8b88cc036a0 /tmp/labels
python /solution/oracle.py
avb submit
