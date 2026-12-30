#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-2320-formal.tar.gz" 8093f823e9a8b1790d67903f04bcdc18d13811b22567c9af383d60b9971f9418 /tmp/labels
python /solution/oracle.py
avb submit
