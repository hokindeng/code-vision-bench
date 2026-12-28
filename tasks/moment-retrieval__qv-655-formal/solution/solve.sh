#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-655-formal.tar.gz" 84358ab7003afc92278d99d1ac6061cb9f2c1f66f13d7f7ffe05bb72c0585fbd /tmp/labels
python /solution/oracle.py
avb submit
