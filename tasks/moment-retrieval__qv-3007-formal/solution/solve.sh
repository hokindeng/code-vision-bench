#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3007-formal.tar.gz" f10f39d84f435b853cb5ad34a66c916f9373d5469bfc0dabb97924c4a956711e /tmp/labels
python /solution/oracle.py
avb submit
