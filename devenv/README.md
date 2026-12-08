# QNX SDP 8.0 dev container

A Docker environment for building for QNX 8.0 and running the QNX QEMU Quick Start Target Image. It leaves the host OS untouched.

- **Base:** Ubuntu 24.04, a host OS that QNX lists for SDP 8.0 and the QEMU target image. [QNX Everywhere release notes](https://www.qnx.com/developers/docs/qnxeverywhere/rel_notes.html)
- **QEMU:** 10.2.1, built from source. QNX's QEMU guide recommends QEMU 10 on 24.04 ([QSTI QEMU guide](https://www.qnx.com/developers/docs/qnxeverywhere/com.qnx.doc.target_images/topic/qsti_qemu/getting_started.html)). The tarball's SHA-256 is pinned in the `Dockerfile`, and its GPG signature was checked against the QEMU release key on 2026-11-23. Vulkan/Venus is not built.
- **Guest networking:** the `virbr0` bridge, DHCP (dnsmasq) and NAT that the QEMU image expects are created **inside the container's network namespace** by `entrypoint.sh`. The host gets no libvirt, no bridge and no firewall rules.
- **Hardware access:** `/dev/kvm` and `/dev/net/tun` are passed through, and the container gets the `NET_ADMIN` capability.
- **No QNX software in the image.** You install the QNX Software Center, SDP 8.0 and the target image into a bind-mounted home directory, by default `~/qnx-devenv/home` on the host (set `QNX_DEVENV_HOME` to change it). Accepting the license and signing in to myQNX are your steps.

## Requirements

- Docker with the user in the `docker` group
- `/dev/kvm` and `/dev/net/tun` on the host
- An X11 or XWayland display for the Software Center GUI and the QEMU window

## First-time setup

```bash
devenv/qnxdev build     # build the image; compiling QEMU takes a few minutes
devenv/qnxdev shell     # start the container and open a shell as 'dev' in /work
```

Inside the container:

1. **Install the QNX Software Center.** Download its Linux installer (`qnx-setup-<version>-linux.run`) from the QNX website with your myQNX account, and save it in this repository's folder, which the container mounts at `/work`. Git ignores `*.run` files.
   ```bash
   bash /work/qnx-setup-*-linux.run
   ```
   Read the license and accept it if you agree. Press Enter to install to the default `~/qnx`. The GUI opens on your desktop.
2. **Install SDP 8.0 and the target image.** In the Software Center, sign in with your myQNX account, then:
   - Choose **Add Installation → QNX Software Development Platform 8.0** and install to `~/qnx800`.
   - In that installation, choose **Available → QNX Software Development Platform → Reference Images → `com.qnx.qnx800.quickstart.qemu`**.
   - Apply any SDP 8.0 updates it offers.
3. **Unpack and boot the target.** Open a new container shell (`devenv/qnxdev shell`) so `qnxsdp-env.sh` is sourced automatically, then:
   ```bash
   cd ~/qnx800/images/qemu && ./unpack_qemu_image.sh
   cd qemu && mkqnximage --run
   ```
4. **Smoke test.** From another container shell:
   ```bash
   make test && make qnx
   ```
   `mkqnximage --getip` (run in the image folder) shows the guest IP.

## Daily use

| Command | What it does |
| --- | --- |
| `devenv/qnxdev shell` | Open a shell. Several can run at once. |
| `devenv/qnxdev status` | Show the container, the bridge and DHCP leases for running guests |
| `devenv/qnxdev down` | Stop and remove the container. The SDK in the home volume is kept. |
| `devenv/qnxdev root` | Open a root shell, for debugging the container itself |

## Removing everything after the hackathon

`devenv/qnxdev uninstall` prints the exact commands:

```bash
docker rm -f qnxdev
docker rmi qnx-devenv:24.04
docker builder prune            # optional: drop the build cache
rm -rf ~/qnx-devenv             # Software Center, SDP, target images, license files
```

No host packages, system files, bridges or firewall rules are created, so nothing else needs rolling back.
