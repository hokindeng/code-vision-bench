#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3566-formal.tar.gz" d1ae1d46a6cc9b9da54a21e157486757705c429e87ba45375c33a4f34b5cfa4c /tmp/labels
python /solution/oracle.py
avb submit
