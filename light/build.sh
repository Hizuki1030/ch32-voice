#!/bin/bash
# build.sh モデル しきい値1 しきい値2 連続回数 -> 生成、ビルド、PC照合、模擬器照合
set -e; cd "$(dirname "$0")"; P=${PYTHON:-python3}; $P gen.py "$@"; $P ../testdata/make.py; make -C fw 2>&1 | grep -E "error|FLASH|RAM:"; ../tools/gcc/*/bin/riscv-none-elf-nm fw/main.elf > fw/main.nm; gcc -O2 -w pc/sim.c -o pc/sim -lm; gcc -O2 -Wall -fwrapv pc/run.c -o pc/run; $P pc/t_match.py "$@" 25; bash pc/t_sim.sh
