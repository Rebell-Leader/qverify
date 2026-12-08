# QNX SDP 8.0 development container.
#
# Base: Ubuntu 24.04, a host OS that QNX lists for SDP 8.0 and the QEMU
# Quick Start Target Image. QEMU 10 is built from source, as the QNX guide
# recommends for 24.04 (without Vulkan/Venus).
#
# The image contains NO QNX software. Install the QNX Software Center, SDP 8.0,
# and the QEMU target image into the mounted home volume yourself, under your
# own myQNX license. See devenv/README.md.

ARG UBUNTU=ubuntu:24.04

FROM ${UBUNTU} AS qemu-build
ARG DEBIAN_FRONTEND=noninteractive
ARG QEMU_VERSION=10.2.1
# Verified on 2026-11-23 with a good GPG signature from the QEMU release key
# CEAC C9E1 5534 EBAB B82D 3FA0 3353 C9CE F108 B584.
ARG QEMU_SHA256=a3717477d8e2c84d630bfffbc20f6cd3293eb45aa1e6dac6d0cc27689991c9e1
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils build-essential pkg-config git \
        python3 python3-venv python3-pip ninja-build bison flex \
        libglib2.0-dev libpixman-1-dev libslirp-dev libsdl2-dev libgtk-3-dev \
        libepoxy-dev libcap-ng-dev libattr1-dev zlib1g-dev libfdt-dev \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/qemu.tar.xz "https://download.qemu.org/qemu-${QEMU_VERSION}.tar.xz" \
    && echo "${QEMU_SHA256}  /tmp/qemu.tar.xz" | sha256sum -c - \
    && tar -xJf /tmp/qemu.tar.xz -C /tmp \
    && cd "/tmp/qemu-${QEMU_VERSION}" \
    && ./configure --prefix=/opt/qemu \
        --target-list=x86_64-softmmu,aarch64-softmmu \
        --enable-kvm --enable-slirp --enable-gtk --enable-sdl \
        --disable-docs --disable-werror \
    && make -j"$(nproc)" \
    && make install \
    && rm -rf /tmp/qemu*

FROM ${UBUNTU}
ARG DEBIAN_FRONTEND=noninteractive
ARG USER_NAME=dev
ARG USER_UID=1000
ARG USER_GID=1000

# Runtime libraries for QEMU, the QNX Software Center GUI (SWT/GTK3) and
# general host-side development, plus in-container networking for the guest.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl wget git make cmake ninja-build build-essential \
        python3 python3-venv python3-pip openssh-client rsync file less \
        vim-tiny sudo gosu xz-utils unzip zip bzip2 cpio jq \
        iproute2 iptables dnsmasq-base iputils-ping netcat-openbsd \
        bridge-utils procps binutils tmux expect \
        libglib2.0-0t64 libpixman-1-0 libslirp0 libsdl2-2.0-0 libgtk-3-0t64 \
        libepoxy0 libcap-ng0 libattr1 libfdt1 libsndio7.0 \
        libwebkit2gtk-4.1-0 libxtst6 libcanberra-gtk3-module xdg-utils \
        fonts-dejavu-core dbus-x11 \
        mtools dosfstools genisoimage e2fsprogs \
    && rm -rf /var/lib/apt/lists/*

COPY --from=qemu-build /opt/qemu /opt/qemu
ENV PATH=/opt/qemu/bin:${PATH}

# Bridge networking for the guest stays inside the container's network
# namespace. The setuid helper is scoped to this image.
RUN mkdir -p /etc/qemu /opt/qemu/etc/qemu \
    && echo "allow virbr0" > /etc/qemu/bridge.conf \
    && ln -sf /etc/qemu/bridge.conf /opt/qemu/etc/qemu/bridge.conf \
    && chmod u+s /opt/qemu/libexec/qemu-bridge-helper

# Replace the stock 'ubuntu' user (UID 1000) with a user matching the host UID,
# so files written to bind mounts keep the host owner.
RUN if id ubuntu >/dev/null 2>&1; then userdel -r ubuntu; fi \
    && groupadd -g "${USER_GID}" "${USER_NAME}" \
    && useradd -m -u "${USER_UID}" -g "${USER_GID}" -s /bin/bash "${USER_NAME}" \
    && echo "${USER_NAME} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/${USER_NAME}" \
    && chmod 0440 "/etc/sudoers.d/${USER_NAME}"

# Source the QNX SDP environment automatically once it is installed.
RUN printf '%s\n' \
    'if [ -f "$HOME/qnx800/qnxsdp-env.sh" ] && [ -z "${QNX_TARGET:-}" ]; then' \
    '  . "$HOME/qnx800/qnxsdp-env.sh" >/dev/null' \
    'fi' > /etc/profile.d/qnxsdp.sh \
    && echo '. /etc/profile.d/qnxsdp.sh' >> /etc/bash.bashrc

COPY entrypoint.sh /usr/local/bin/qnx-devenv-entrypoint
RUN chmod 0755 /usr/local/bin/qnx-devenv-entrypoint

ENV QNX_DEVENV=1
WORKDIR /work
ENTRYPOINT ["/usr/local/bin/qnx-devenv-entrypoint"]
CMD ["sleep", "infinity"]
