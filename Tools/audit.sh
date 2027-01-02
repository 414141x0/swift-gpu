#!/bin/zsh
# Compiles the header with pointer authentication and cleared memory, and every module as Embedded Swift with strict memory safety and warnings as errors,
# checks that none of them says `unsafe`, and that what is in Tools/refused doesn't compile.
# Build the package once before: that fetches what it depends on. Usage: Tools/audit.sh [path to swiftc].
# With BESIDE=1 it takes the packages in the folders beside this one instead, for work on several of them.
set -e
root=${0:A:h:h}
swiftc=${1:-swiftc}
out=$(mktemp -d)
trap "rm -rf '$out'" EXIT
export SDKROOT=${SDKROOT:-$(xcrun --show-sdk-path)}
found() { local all=($root/.build/checkouts/$1/Sources(N) $root/../$1/Sources(N)); print $all[${BESIDE:+-}1] }
sync=$(found swift-sync) shaders=$(found swift-shaders) parallel=$(found swift-parallel) simd=$(found swift-simd)
flags=(-O -wmo -parse-as-library -swift-version 6 -enable-experimental-feature Embedded
       -enable-experimental-feature Lifetimes -enable-experimental-feature RawLayout -enable-experimental-feature StaticExclusiveOnly -enable-experimental-feature Extern -enable-experimental-feature BuiltinModule
       -strict-memory-safety -I $out -Xcc -fmodule-map-file=$sync/CSync/include/module.modulemap -I $parallel/CParallel -I $simd/CMatrix)
failed=0
# The header is Objective-C, which has no `-fbounds-safety`: it checks every range by itself.
print '#include "bytes.h"' > $out/header.m
for how in "arm64-apple-macos27.0" "arm64e-apple-macos27.0 -fptrauth-intrinsics -fptrauth-returns"; do
    xcrun clang -target ${=how} -fobjc-arc -O2 -ftrivial-auto-var-init=zero -fstack-protector-strong -Wall -Wextra -Werror -Wno-unused-function -I $root/Sources/CMetalBytes -c $out/header.m -o $out/header.o
done
print "CMetalBytes: ok"
# The program that writes `@Kernel`, `@Drawing` and `@Storable` down.
$swiftc -O -swift-version 6 -parse-as-library -module-name ShaderDialectPlugin -o $out/plugin $shaders/ShaderDialectPlugin/*.swift
flags+=(-load-plugin-executable $out/plugin#ShaderDialectPlugin)
for folder in $sync/Sync $parallel/Parallel $simd/{SIMDKit,MatrixKit} $shaders/{ShaderIR,Shaders,ShaderDialect,ShaderRays,ShaderTensors,ShaderCommands} $root/Sources/{GPU,GPURays,GPUTensors,GPULists,GPUOnCPU}; do
    # What belongs to a package may use what is for the package only.
    m=${folder:t} package=swift_gpu more=(-warnings-as-errors)
    [[ $folder = $shaders/* ]] && package=swift_shaders
    # These have an audit of their own.
    [[ $folder = $sync/* ]] && more=()
    [[ $folder = $parallel/* ]] && more=(-enable-upcoming-feature InternalImportsByDefault -enable-upcoming-feature NonisolatedNonsendingByDefault)
    [[ $folder = $simd/* ]] && more=(-enable-experimental-feature SafeInteropWrappers)
    if $swiftc $flags $more -package-name $package -module-name $m -emit-module -emit-module-path $out/$m.swiftmodule \
        -emit-object -o $out/$m.o $folder/**/*.swift 2> $out/log; then
        print "$m: ok ($(stat -f %z $out/$m.o) bytes)"
    else
        print "$m: FAILED"; grep -E "error:|warning:|Stack dump" -A3 $out/log | head -40 || tail -20 $out/log; failed=1
    fi
    [[ $m = Sync ]] && continue
    # Comments may use the word.
    if sed 's,//.*,,' $folder/**/*.swift | grep -nE '(^|[^a-zA-Z])(unsafe|@safe|@unchecked)([^a-zA-Z]|$)|Unsafe[A-Z][a-zA-Z]*Pointer'; then
        print "$m: contains unsafe code"; failed=1
    fi
done
# What must not compile: each of these does one thing that would let two get at the same memory, or a shader at something else than it was made for.
for f in $root/Tools/refused/*.swift; do
    if $swiftc $flags -package-name program -module-name Refused -emit-object -o $out/refused.o $f 2> $out/log; then
        print "${f:t}: compiles, but must not"; failed=1
    elif ! grep -E '^[^ ]+:[0-9]+:[0-9]+: error:' $out/log | grep -qF "$(sed -n '1s,^// ,,p' $f)"; then
        print "${f:t}: refused, but not for the reason in its first line:"; grep -E "error:" $out/log; failed=1
    else
        print "${f:t}: refused"
    fi
done
exit $failed
