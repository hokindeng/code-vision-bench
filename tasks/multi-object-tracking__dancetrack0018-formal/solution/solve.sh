#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0018-formal.tar.gz" 2919d1006e9e4553087efb6e57ae5fb7e8cc535583559e0c3391c7dbc1d2bea4 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
