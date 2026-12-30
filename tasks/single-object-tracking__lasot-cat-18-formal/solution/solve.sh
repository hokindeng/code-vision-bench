#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-cat-18-formal.tar.gz" db0d23b6362403294e507158e9c013f1c184486c4c641427018da041952e9d69 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
