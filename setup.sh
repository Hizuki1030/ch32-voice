#!/bin/bash
# ビルドと書き込みの道具を tools/ に取ってくる (Linux x64)。minichlink には libusb と libudev の開発用パッケージが必要: sudo apt install build-essential git curl libusb-1.0-0-dev libudev-dev
set -e; cd "$(dirname "$0")"; mkdir -p tools/gcc; cd tools
get() { [ -d "$1" ] || git clone "https://github.com/cnlohr/$1"; git -C "$1" checkout -q "$2"; }
get ch32fun b199fa5163743c5fdc7105207fcb2e3ec694a434
get rv003usb 69773d9df6593f98f3d407e66a1a03e8849524db
V=15.2.0-1; F=xpack-riscv-none-elf-gcc-$V-linux-x64.tar.gz
if [ ! -d gcc/xpack-riscv-none-elf-gcc-$V ]; then
  curl -fL -o gcc/$F https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases/download/v$V/$F
  (cd gcc; echo "aaaa8060c914851a3e5ee1ba82cc3d6f80972f90638a05c6e823a37557a33758  $F" | sha256sum -c -; tar xf $F; rm $F)
fi
make -C ch32fun/minichlink minichlink
