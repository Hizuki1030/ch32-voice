T := ../../tools
TARGET := main
CH32FUN := $(T)/ch32fun/ch32fun
TARGET_MCU := CH32V003
PREFIX := $(abspath $(T)/gcc/xpack-riscv-none-elf-gcc-15.2.0-1/bin)/riscv-none-elf
NEWLIB := $(abspath $(T)/gcc/xpack-riscv-none-elf-gcc-15.2.0-1/riscv-none-elf/include)
ADDITIONAL_C_FILES := $(T)/rv003usb/rv003usb/rv003usb.S $(T)/rv003usb/rv003usb/rv003usb.c
EXTRA_CFLAGS := -I. -I$(T)/rv003usb/lib -I$(T)/rv003usb/rv003usb -fwrapv -Wno-cpp
all : build
include $(CH32FUN)/ch32fun.mk
build : $(TARGET).bin
clean : cv_clean
