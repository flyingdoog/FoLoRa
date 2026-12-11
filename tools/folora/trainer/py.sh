#!/system/bin/sh
# Run a standalone CPython 3.12 (glibc build) on Android without root, through an Ubuntu base's dynamic loader.
# FOLORA_ENV: the environment directory that scripts/phone_setup.sh filled (rootfs/, python/, home/, tmp/).
E=${FOLORA_ENV:-/data/local/tmp/folora/env}
L=$E/rootfs/usr/lib/aarch64-linux-gnu
export HOME=$E/home TMPDIR=$E/tmp USER=shell LOGNAME=shell LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUTF8=1 PYTHONHOME=$E/python \
  PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$E/home/hf TOKENIZERS_PARALLELISM=false
exec $L/ld-linux-aarch64.so.1 --library-path $L:$E/python/lib $E/python/bin/python3.12 "$@"
