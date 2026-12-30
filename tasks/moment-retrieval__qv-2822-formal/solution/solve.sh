#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-2822-formal.tar.gz" 4fd747ac8b1dde6b4d8a0621f9747c0bd29e184823c86af2e576e5162fa08684 /tmp/labels
python /solution/oracle.py
avb submit
