#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-7825-formal.tar.gz" 69e3f34ce18ec961dbe923f84401ff6494e32f9952bcb39135cabfcad70b2105 /tmp/labels
python /solution/oracle.py
avb submit
