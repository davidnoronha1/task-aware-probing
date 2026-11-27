#!/bin/bash
set -e
G=$DATA_ROOT/g5
$G/build_libs.sh >> $G/build_libs.log 2>&1
$G/run_all.sh > $G/run_all.log 2>&1 &
$G/build_libs2.sh > $G/build_libs2.log 2>&1
wait
