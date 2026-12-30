#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0035-formal.tar.gz" 5bf5ee99cd12e9025169d2e12d76eda217d9ab4cdd7b0771d804d5a252c09cb2 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
