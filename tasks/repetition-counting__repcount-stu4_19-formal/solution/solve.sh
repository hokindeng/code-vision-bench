#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu4_19-formal.tar.gz" b47e5d47e3e6e337cdd7a57ce6ff945c6b255ba01f311c6b9140a327d7465467 /tmp/labels
python /solution/oracle.py
avb submit
