#!/bin/bash
# 書き込み用 fw/main.bin と、PCの模擬器を作る
set -e; cd "$(dirname "$0")/.."; python3 ../testdata/make.py; make -C fw 2>&1 | grep -E "warning|error|FLASH|RAM:" ; ../tools/gcc/*/bin/riscv-none-elf-nm fw/main.elf > fw/main.nm; gcc -O2 -w pc/sim.c -o pc/sim -lm; gcc -O2 -Wall -fwrapv pc/run.c -o pc/run
