#!/bin/bash
# Copy system configuration by name. Never inherit host keys, accounts or
# package and registry configuration from a development image.
set -euo pipefail
mkdir -p /platform/{run/metainfer,var/log/meta-infer,root,tmp,etc/ssl,home,dev,proc,sys}
cd /platform
chmod 1777 tmp
cp -a /bin /sbin /lib /lib64 .
if [[ -e /NGC-DL-CONTAINER-LICENSE ]]; then cp -a /NGC-DL-CONTAINER-LICENSE .; fi
for path in /etc/{alternatives,ld.so.cache,ld.so.conf,ld.so.conf.d,libibverbs.d,rdma,libnl-3,os-release,localtime,ssl/certs,ssl/openssl.cnf,nsswitch.conf,services,protocols,networks,mime.types,fonts,python3,python3.12}; do
    if [[ -e "$path" ]]; then cp -a --parents "$path" .; fi
done
printf 'root:x:0:0:root:/root:/bin/bash\n' > etc/passwd
printf 'root:x:0:\n' > etc/group
for name in opt sgl-workspace hy4-align; do
    ln -s "/run/metainfer/active/$name" "$name"
done
