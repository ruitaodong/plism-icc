#!/bin/sh
# Release "300": a seeded sample of 300 tiles (seed 42) from every file matching the pattern, written to
# 300-<path> (plism-dataset/X.h5 -> 300-plism-dataset/X.h5; create that folder first). The default pattern
# selects the P files; license.md describes the release (same tile ids for both scanners).
# usage: sh data_prep/extract300.sh ['plism-dataset/*GT450*']
HERE=$(dirname "$0")
ls -1 ${1:-plism-dataset/*P*} | xargs -P13 -I% python3 "$HERE/sample_tiles.py" % 300-% 300 42
