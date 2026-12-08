#!/usr/bin/env bash
# Runs as root inside the container. It creates the virbr0 bridge, DHCP and NAT
# that the QNX QEMU target image expects, all inside this container's network
# namespace, then drops to the unprivileged user.
set -euo pipefail

BR=virbr0
NET=192.168.122

if ! ip link show "$BR" >/dev/null 2>&1; then
    ip link add "$BR" type bridge
    ip addr add "$NET.1/24" dev "$BR"
    ip link set "$BR" up
    iptables -t nat -A POSTROUTING -s "$NET.0/24" ! -d "$NET.0/24" -j MASQUERADE
    # Guests are disposable test machines with root SSH. By default they reach only this
    # container (DHCP and SSH), not the host, the LAN or the internet.
    # Set QNX_GUEST_INTERNET=1 on `qnxdev up` to allow routed traffic again.
    if [ "${QNX_GUEST_INTERNET:-0}" != 1 ]; then
        iptables -I FORWARD -i "$BR" -j DROP
    fi
    dnsmasq --interface="$BR" --bind-interfaces --except-interface=lo \
        --dhcp-range="$NET.10,$NET.100,12h" \
        --dhcp-leasefile=/run/dnsmasq-virbr0.leases \
        --pid-file=/run/dnsmasq-virbr0.pid
fi

exec gosu "${QNX_DEVENV_USER:-dev}" "$@"
