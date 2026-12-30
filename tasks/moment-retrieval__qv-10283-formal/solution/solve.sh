#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-10283-formal.tar.gz" 6d689d4867b411ae108f5e443a37f23e730e403c9a9428fa0e37568c0c49ec0a /tmp/labels
python /solution/oracle.py
avb submit
