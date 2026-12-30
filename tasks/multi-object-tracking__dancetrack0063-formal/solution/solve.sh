#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0063-formal.tar.gz" fd53814b62be5a2487f3e63869b38f35877035b00111ce216fde51b5e977dd5f /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
