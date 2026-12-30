#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0090-formal.tar.gz" 86f302bc6952b0fe5c5df28620d05155afec9f7c420846b8120e58f74413bf87 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
