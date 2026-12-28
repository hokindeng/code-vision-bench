#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-6956-formal.tar.gz" e83ade282bdd6be3a6fc1c0df042104b9a6817de736d6203a772e660c6108da9 /tmp/labels
python /solution/oracle.py
avb submit
