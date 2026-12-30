#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-dog-1-formal.tar.gz" eb87a23ca5d72e7aff238db6d4f51bc3401440f04bb0b87e2548ca4a1adcfbbc /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
