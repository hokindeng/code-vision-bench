#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-2302-formal.tar.gz" bc917f4fb45b5a66760aa92c1ccf197d1ac4c0f12d8dab3837ed48ca033e9969 /tmp/labels
python /solution/oracle.py
avb submit
