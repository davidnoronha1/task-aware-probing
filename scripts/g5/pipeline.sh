#!/bin/bash
set -e
G="$(cd "$(dirname "$0")" && pwd)"
$G/build_libs.sh >> $G/build_libs.log 2>&1
$G/run_all.sh > $G/run_all.log 2>&1 &
$G/build_libs2.sh > $G/build_libs2.log 2>&1
wait
