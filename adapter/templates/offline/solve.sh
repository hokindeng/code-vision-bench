#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "{{LABEL_URL}}" {{LABEL_SHA256}} /tmp/labels
python /solution/oracle.py
avb submit
