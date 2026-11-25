#!/bin/sh
# Replace the CMake compiler for this target with the musl compiler.
compiler=$1
shift 2
exec "$compiler" "$@"
