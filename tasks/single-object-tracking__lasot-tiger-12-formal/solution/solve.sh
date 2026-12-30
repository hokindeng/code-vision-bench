#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-tiger-12-formal.tar.gz" 7f34827b858b342ef4b628754fd6c89eb8ba12d98251a32712dddf9d5cc50775 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
