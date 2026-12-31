#!/bin/zsh
# Compiles the header with pointer authentication and cleared memory, and every module as Embedded Swift with strict memory safety and warnings as errors,
# checks that none of them says `unsafe`, and that what is in Tools/refused doesn't compile. Usage: Tools/audit.sh [path to swiftc].
set -e
root=${0:A:h:h}
swiftc=${1:-swiftc}
out=$(mktemp -d)
trap "rm -rf '$out'" EXIT
export SDKROOT=${SDKROOT:-$(xcrun --show-sdk-path)}
flags=(-O -wmo -package-name swift_gpu -parse-as-library -swift-version 6 -enable-experimental-feature Embedded
       -enable-experimental-feature Lifetimes -strict-memory-safety -warnings-as-errors -I $out)
targets=(GPU)
failed=0
# The header is Objective-C, which has no `-fbounds-safety`: it checks every range by itself.
print '#include "bytes.h"' > $out/header.m
for how in "arm64-apple-macos27.0" "arm64e-apple-macos27.0 -fptrauth-intrinsics -fptrauth-returns"; do
    xcrun clang -target ${=how} -fobjc-arc -O2 -ftrivial-auto-var-init=zero -fstack-protector-strong -Wall -Wextra -Werror -Wno-unused-function -I $root/Sources/CMetalBytes -c $out/header.m -o $out/header.o
done
print "CMetalBytes: ok"
for m in $targets; do
    sources=($root/Sources/$m(N) $root/Packages/*/Sources/$m(N) $root/.build/checkouts/*/Sources/$m(N))
    if $swiftc $flags -module-name $m -emit-module -emit-module-path $out/$m.swiftmodule \
        -emit-object -o $out/$m.o $sources[1]/**/*.swift 2> $out/log; then
        print "$m: ok ($(stat -f %z $out/$m.o) bytes)"
    else
        print "$m: FAILED"; grep -E "error:|warning:|Stack dump" -A3 $out/log | head -40 || tail -20 $out/log; failed=1
    fi
    # Comments may use the word.
    if sed 's,//.*,,' $sources[1]/**/*.swift | grep -nE '(^|[^a-zA-Z])(unsafe|@safe|@unchecked)([^a-zA-Z]|$)|Unsafe[A-Z][a-zA-Z]*Pointer'; then
        print "$m: contains unsafe code"; failed=1
    fi
done
# What must not compile: each of these does one thing that would let two get at the same memory.
for f in $root/Tools/refused/*.swift; do
    if $swiftc $flags -module-name Refused -emit-object -o $out/refused.o $f 2> $out/log; then
        print "${f:t}: compiles, but must not"; failed=1
    elif ! grep -qF "$(sed -n '1s,^// ,,p' $f)" $out/log; then
        print "${f:t}: refused, but not for the reason in its first line:"; grep -E "error:" $out/log; failed=1
    else
        print "${f:t}: refused"
    fi
done
exit $failed
