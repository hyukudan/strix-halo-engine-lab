# syntax=docker/dockerfile:1
# Blueprint template — unbuilt pending first CI image build & smoke test.
# Base images match the digest-pinned containers in .github/workflows/packages.yml and ci.yml.

ARG ROCM_BUILDER_IMAGE=rocm/dev-ubuntu-24.04@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054
ARG RUNTIME_BASE_IMAGE=ubuntu:24.04@sha256:9c7f200c07e3d4a03e7249d2c16bf66a51120fb876aa2242cf31451412543289

FROM ${ROCM_BUILDER_IMAGE} AS builder

ARG HIP_ARCHS=gfx1151

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        cmake \
        git \
        hip-dev \
        ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

# Flags match packaging/package.sh (hip mode) and .github/workflows/packages.yml (linux-hip).
RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr \
        -DBUILD_TESTING=OFF \
        -DSTRIX_PACKAGING=ON \
        -DCMAKE_SKIP_INSTALL_ALL_DEPENDENCY=ON \
        -DSTRIX_LEGACY_MAINS=OFF \
        -DSTRIX_WARNINGS_AS_ERRORS=ON \
        -DSTRIX_ENABLE_HIP_RUNTIME=ON \
        -DSTRIX_HIP_ARCHS="${HIP_ARCHS}" \
        -DCMAKE_HIP_ARCHITECTURES="${HIP_ARCHS}" \
        -DSTRIX_PACKAGE_INSTALL_RPATH=/opt/rocm/lib \
    && targets="$(sed -En 's/^  (core|hip):([A-Za-z0-9_.-]+)$/\2/p' build/packaging/build-hip.txt)" \
    && cmake --build build --parallel "$(nproc)" --target ${targets} \
    && DESTDIR=/stage cmake --install build --component core --strip \
    && DESTDIR=/stage cmake --install build --component hip --strip \
    && mkdir -p /rocm-runtime/lib \
    && cp -a /opt/rocm/lib/*.so* /rocm-runtime/lib/

FROM ${RUNTIME_BASE_IMAGE} AS runtime

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        libdrm-amdgpu1 \
        libdrm2 \
        libelf1t64 \
        libnuma1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /rocm-runtime/lib /opt/rocm/lib
COPY --from=builder /stage/usr /usr
COPY --from=builder /stage/etc/strix /etc/strix

RUN echo "/opt/rocm/lib" > /etc/ld.so.conf.d/rocm.conf && ldconfig

RUN useradd --system --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin strix
USER strix

EXPOSE 8080
ENTRYPOINT ["strix-serve"]
CMD ["--help"]
