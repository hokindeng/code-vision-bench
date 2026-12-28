#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/repetition-counting/repcount-stu9_71-formal.tar.gz" 0cd5de4e7d604699ae2647f4561c640ff00852f51118f5acd506da9319f8ea7a /tmp/labels
python /solution/oracle.py
avb submit
