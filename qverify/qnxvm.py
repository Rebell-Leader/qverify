#!/usr/bin/env python3
"""Manage QNX 8.0 QEMU guests for qverify (runs inside the dev container).

The QNX Everywhere QEMU Quick Start image cannot be rebuilt with a stock SDP
(its mkqnximage config references QNX CI paths), so this tool treats the shipped
image as read-only:

  prepare  copy the shipped disk to a qcow2 base, boot it once, install this
           container's SSH public key for root over the serial console, sync, stop.
  boot     cold-boot a guest from the prepared base with -snapshot (every boot
           starts from the same disk state) and wait until SSH answers.
  ssh/scp  run commands or copy files on a booted guest.
  stop     stop a guest.

QEMU arguments mirror QNX's mkqnximage/qemu/runimage, minus the GPU display.
Usage: qnxvm.py {prepare|boot|stop|ip|ssh|scp|status} [--slot N] ...
"""
import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
IMAGE_DIR = Path(os.environ.get("QNX_QEMU_IMAGE", HOME / "qnx800/images/qemu/qemu"))
VM_ROOT = Path(os.environ.get("QNXVM_ROOT", HOME / "qnxvm"))
BASE = VM_ROOT / "base.qcow2"
SSH_KEY = HOME / ".ssh/id_ed25519"
LEASES = Path("/run/dnsmasq-virbr0.leases")
SSH_OPTS = [
    "-i", str(SSH_KEY),
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
    "-o", "ConnectTimeout=3",
    "-o", "BatchMode=yes",
]


def log(msg):
    print(f"[qnxvm] {msg}", file=sys.stderr, flush=True)


def slot_dir(slot):
    d = VM_ROOT / f"slot{slot}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def slot_mac(slot):
    return f"52:54:00:51:00:{slot:02x}"


def pid_of(slot):
    pidfile = slot_dir(slot) / "qemu.pid"
    try:
        pid = int(pidfile.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def qemu_cmd(slot, disk, snapshot, cpus, ram):
    d = slot_dir(slot)
    drive = f"file={disk},if=ide,id=drv0"
    if snapshot:
        drive += ",snapshot=on"
    return [
        "qemu-system-x86_64",
        "-smp", str(cpus), "-enable-kvm", "-cpu", "host", "-m", ram,
        "-drive", drive,
        "-netdev", "bridge,br=virbr0,id=net0",
        "-device", f"virtio-net-pci,netdev=net0,mac={slot_mac(slot)}",
        "-kernel", str(IMAGE_DIR / "output/ifs.bin"),
        "-object", "rng-random,filename=/dev/urandom,id=rng0",
        "-device", "virtio-rng-pci,rng=rng0",
        "-vga", "none", "-display", "none",
        "-chardev", f"socket,id=ser0,path={d / 'serial.sock'},server=on,wait=off,logfile={d / 'serial.log'}",
        "-serial", "chardev:ser0",
        "-monitor", "none",
        "-pidfile", str(d / "qemu.pid"),
        "-daemonize",
    ]


def start(slot, disk, snapshot, cpus=4, ram="2G"):
    if pid_of(slot):
        stop(slot)
    d = slot_dir(slot)
    for f in ("serial.log", "serial.sock", "qemu.pid"):
        (d / f).unlink(missing_ok=True)
    cmd = qemu_cmd(slot, disk, snapshot, cpus, ram)
    (d / "qemu.cmd").write_text(" ".join(cmd) + "\n")
    subprocess.run(cmd, check=True)
    log(f"slot {slot}: QEMU started (pid {pid_of(slot)}), mac {slot_mac(slot)}")


def stop(slot):
    pid = pid_of(slot)
    if not pid:
        return
    os.kill(pid, 15)
    for _ in range(50):
        if not pid_of(slot):
            break
        time.sleep(0.1)
    else:
        os.kill(pid, 9)
    log(f"slot {slot}: stopped")


def lease_ip(slot):
    mac = slot_mac(slot)
    try:
        lines = LEASES.read_text().splitlines()
    except OSError:
        return None
    # dnsmasq lines: "<expiry> <mac> <ip> <hostname> <client-id>". Newest lease = latest expiry.
    leases = [(int(f[0]), f[2]) for f in (l.split() for l in lines)
              if len(f) >= 3 and f[1].lower() == mac and f[0].isdigit()]
    return max(leases)[1] if leases else None


def ssh(ip, command, timeout=60, check=False):
    return subprocess.run(["ssh", *SSH_OPTS, f"root@{ip}", command],
                          capture_output=True, text=True, timeout=timeout, check=check)


def wait_ssh(slot, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not pid_of(slot):
            raise RuntimeError(f"slot {slot}: QEMU exited during boot; see {slot_dir(slot) / 'serial.log'}")
        ip = lease_ip(slot)
        if ip:
            try:
                if ssh(ip, "echo ok", timeout=8).stdout.strip() == "ok":
                    return ip, time.time() - t0
            except subprocess.TimeoutExpired:
                pass
        time.sleep(1)
    raise TimeoutError(f"slot {slot}: no SSH within {timeout}s; see {slot_dir(slot) / 'serial.log'}")


class Console:
    """Minimal expect-style driver for the guest serial console."""

    def __init__(self, path, timeout=90):
        t0 = time.time()
        while True:
            try:
                self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.s.connect(str(path))
                break
            except OSError:
                if time.time() - t0 > timeout:
                    raise
                time.sleep(0.2)
        self.buf = ""

    def expect(self, pattern, timeout=120):
        rx = re.compile(pattern)
        t0 = time.time()
        while time.time() - t0 < timeout:
            m = rx.search(self.buf)
            if m:
                self.buf = self.buf[m.end():]
                return m
            self.s.settimeout(1.0)
            try:
                data = self.s.recv(4096)
                if data:
                    self.buf += data.decode(errors="replace")
            except socket.timeout:
                self.s.sendall(b"\r")  # nudge the console to print a prompt
        raise TimeoutError(f"console: no match for {pattern!r}; tail={self.buf[-300:]!r}")

    def send(self, text):
        self.s.sendall(text.encode())

    def run(self, command, timeout=60):
        """Run a shell command on a logged-in console; return its output."""
        tag = f"__Q{int(time.time() * 1000) % 100000}__"
        # The marker is split in the typed text so the echo of the command never matches it.
        self.send(f"{command}; echo {tag[:4]}\"\"{tag[4:]}$?\r")
        m = self.expect(re.escape(tag) + r"(\d+)", timeout=timeout)
        return m.string[:m.start()], int(m.group(1))


def cmd_prepare(args):
    if not SSH_KEY.exists():
        sys.exit(f"missing {SSH_KEY}; create it with ssh-keygen -t ed25519")
    VM_ROOT.mkdir(parents=True, exist_ok=True)
    src = IMAGE_DIR / "output/disk-qemu.vmdk"
    log(f"converting {src} -> {BASE}")
    tmp = BASE.with_suffix(".tmp.qcow2")
    subprocess.run(["qemu-img", "convert", "-O", "qcow2", str(src), str(tmp)], check=True)
    start(args.slot, tmp, snapshot=False)
    con = Console(slot_dir(args.slot) / "serial.sock")
    con.expect(r"login:", timeout=180)
    # Documented default credentials of the local QEMU Quick Start image (local VM only).
    con.send("root\r")
    con.expect(r"[Pp]assword:", timeout=30)
    con.send(os.environ.get("QNXVM_ROOT_PASSWORD", "root") + "\r")
    con.expect(r"#\s*$|# ", timeout=30)
    pub = (SSH_KEY.with_suffix(".pub")).read_text().strip()
    _, rc = con.run("mkdir -p ~/.ssh && chmod 700 ~/.ssh && "
                    f"echo '{pub}' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys")
    if rc:
        sys.exit("failed to install the SSH key")
    # The QSTI drop-in 98-qnx_qsti.conf sets 'PermitRootLogin no' and 'UsePAM yes'
    # (PAM initialisation fails for root sessions on this image). sshd keeps the first
    # value it reads, so an earlier drop-in enables key-only root login for this local VM.
    _, rc = con.run("printf '%s\\n' '# qverify: key-only root login for the local test VM' "
                    "'PermitRootLogin prohibit-password' 'UsePAM no' "
                    "> /etc/ssh/sshd_config.d/00-qverify.conf && slay -f sshd; sleep 3; sync")
    log("key installed for root; sshd drop-in 00-qverify.conf written; sshd restarted by slm")
    ip, secs = wait_ssh(args.slot)
    info = ssh(ip, "uname -a; getconf _CS_RELEASE 2>/dev/null; pidin info | head -5; ls /usr/bin/python3* 2>/dev/null").stdout
    log(f"ssh ok at {ip} after {secs:.1f}s\n{info}")
    ssh(ip, "sync")
    stop(args.slot)
    shutil.move(str(tmp), str(BASE))
    log(f"prepared base: {BASE}")


def cmd_boot(args):
    if not BASE.exists():
        sys.exit("base image missing: run 'qnxvm.py prepare' first")
    start(args.slot, BASE, snapshot=True, cpus=args.cpus, ram=args.ram)
    ip, secs = wait_ssh(args.slot, timeout=args.timeout)
    print(json.dumps({"slot": args.slot, "ip": ip, "boot_to_ssh_s": round(secs, 1)}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "boot", "stop", "ip", "status", "ssh", "scp"):
        sp = sub.add_parser(name)
        sp.add_argument("--slot", type=int, default=1)
        if name == "boot":
            sp.add_argument("--cpus", type=int, default=4)
            sp.add_argument("--ram", default="2G")
            sp.add_argument("--timeout", type=int, default=120)
        if name == "ssh":
            sp.add_argument("command", nargs=argparse.REMAINDER)
        if name == "scp":
            sp.add_argument("src")
            sp.add_argument("dst")
    args = p.parse_args()

    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "boot":
        cmd_boot(args)
    elif args.cmd == "stop":
        stop(args.slot)
    elif args.cmd == "ip":
        print(lease_ip(args.slot) or "")
    elif args.cmd == "status":
        print(json.dumps({"slot": args.slot, "pid": pid_of(args.slot), "ip": lease_ip(args.slot)}))
    elif args.cmd == "ssh":
        ip = lease_ip(args.slot)
        os.execvp("ssh", ["ssh", *SSH_OPTS, f"root@{ip}", " ".join(args.command)])
    elif args.cmd == "scp":
        ip = lease_ip(args.slot)
        dst = args.dst.replace("guest:", f"root@{ip}:")
        src = args.src.replace("guest:", f"root@{ip}:")
        os.execvp("scp", ["scp", *SSH_OPTS, src, dst])


if __name__ == "__main__":
    main()
