#!/bin/sh
set -eu

fail() {
    echo "strix-usb4 DKMS: $*" >&2
    exit 1
}

[ "$#" -eq 2 ] || fail "usage: build.sh KERNEL_RELEASE KERNEL_BUILD_DIR"
release=$1
kernel=$2
cd "$(dirname "$0")"
config="$kernel/include/config/auto.conf"

[ -s "$config" ] && [ -s "$kernel/Module.symvers" ] ||
    fail "install the configured kernel headers and Module.symvers for $release"
grep -qx 'CONFIG_USB4=m' "$config" ||
    fail "$release must provide the Thunderbolt core as a module (CONFIG_USB4=m)"
grep -qx 'CONFIG_USB4_CONFIGFS=m' "$config" &&
    grep -Eq '^CONFIG_CONFIGFS_FS=[my]$' "$config" ||
    fail "$release must enable USB4 configfs support"
grep -qx 'CONFIG_DMA_SHARED_BUFFER=y' "$config" ||
    fail "$release must enable DMA-BUF support"
if grep -Eq '^CONFIG_USB4_(STREAM|NET)=y$' "$config"; then
    fail "$release has a built-in USB4 stream or network driver"
fi

# A distro module outside this set may have been built for the original core ABI.
dependencies="$(dirname "$kernel")/modules.dep"
if [ -r "$dependencies" ]; then
    consumers=$(awk -F ': ' '
        $1 !~ /(^|\/)thunderbolt(_stream|_net)?[.]ko([.][^ /]+)?$/ &&
        $2 ~ /(^|[ /])thunderbolt[.]ko([.][^ /]+)?( |$)/ { print $1 }
    ' "$dependencies")
    [ -z "$consumers" ] || fail "other modules depend on the stock thunderbolt core: $consumers"
fi

[ -f include/linux/thunderbolt.h ] && [ -f include/uapi/linux/strix_gpu_stream.h ] ||
    fail "the patched sources are missing; stage them with ds41-pair driver --dkms"

if [ -f drivers/thunderbolt/gpu_stream.c ] && [ -f patches/0001-sgu-batch-step-ioctl.patch ] &&
   ! grep -q 'SGU_IOC_STEP' drivers/thunderbolt/gpu_stream.c; then
    command -v patch >/dev/null 2>&1 || fail "patch is required to apply DKMS overlay patches"
    patch -p1 --forward --batch -i patches/0001-sgu-batch-step-ioctl.patch ||
        fail "failed to apply patches/0001-sgu-batch-step-ioctl.patch"
fi

# Build together so modpost binds the two clients to the replacement core.
# The distro supplies the configuration, toolchain settings and kernel symbols.
make -C "$kernel" M="$PWD" CONFIG_USB4_STREAM=m CONFIG_USB4_NET=m \
    CONFIG_USB4_DMA_TEST= CONFIG_USB4_KUNIT_TEST= KBUILD_MODPOST_WARN= modules

for module in drivers/thunderbolt/thunderbolt.ko drivers/thunderbolt/thunderbolt_stream.ko \
              drivers/net/thunderbolt/thunderbolt_net.ko; do
    vermagic=$(modinfo -F vermagic "$module") || fail "cannot read $module"
    [ "${vermagic%% *}" = "$release" ] || fail "$module was built for $vermagic, expected $release"
done
