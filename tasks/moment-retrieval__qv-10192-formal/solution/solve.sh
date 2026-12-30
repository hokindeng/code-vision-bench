#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-10192-formal.tar.gz" f428de39dc11cbb098c3b6ab56d47df7138ec1a36dfa522302e2412e81c8cc36 /tmp/labels
python /solution/oracle.py
avb submit
