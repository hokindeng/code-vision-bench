#!/bin/sh
set -e
python /solution/fetch.py "{{LABEL_URL}}" {{LABEL_SHA256}} /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
