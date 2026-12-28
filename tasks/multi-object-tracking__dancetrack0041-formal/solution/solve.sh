#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0041-formal.tar.gz" db84c316d0e5944f15d452048fc9acb3cc5ce1572d56c9922117a4402b81fda5 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
