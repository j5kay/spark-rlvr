#!/bin/bash
#
# Snippets from: https://build.nvidia.com/spark/nccl/stacked-sparks
#
# **NOTE**:
#  Full bandwidth can be achieved with just one QSFP cable. When two QSFP cables are
#  connected, all four interfaces must be assigned IP addresses to obtain full bandwidth.
#
# --> Some option in the `mpirun` tool to use them both?
#
#
# Find active interfaces via `ibdev2netdev`:
#
# $ ibdev2netdev
# roceP2p1s0f0 port 1 ==> enP2p1s0f0np0 (Down)
# roceP2p1s0f1 port 1 ==> enP2p1s0f1np1 (Up)
# rocep1s0f0 port 1 ==> enp1s0f0np0 (Down)
# rocep1s0f1 port 1 ==> enp1s0f1np1 (Up)
# $
#
# Get ipv4 address on the Up interface (ignore 'enP2' interfaces)
#
# $ ip addr show enp1s0f1np1
# 4: enp1s0f1np1: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 1500 qdisc mq state UP group default qlen 1000
#     link/ether fc:4c:ea:f9:4c:ac brd ff:ff:ff:ff:ff:ff
#     inet 192.168.200.13/24 brd 192.168.200.255 scope global noprefixroute enp1s0f1np1
#        valid_lft forever preferred_lft forever
#     inet6 fe80::fe4c:eaff:fef9:4cac/64 scope link 
#        valid_lft forever preferred_lft forever
# $
#
# --> Here, it's 192.168.200.13
# (do this on the other node as well to fill in the IP addresses for the `mpirun` command)
#

# Set the UP network interface environment variables (from above)
export UCX_NET_DEVICES=enp1s0f1np1
export NCCL_SOCKET_IFNAME=enp1s0f1np1
export OMPI_MCA_btl_tcp_if_include=enp1s0f1np1

# Run the all_gather performance test across both nodes (replace the IP addresses with the ones you found in the previous step)
# Simple/fast
mpirun -np 2 \
  -H 192.168.200.12:1,192.168.200.13:1 \
  --mca plm_rsh_agent "ssh -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no" \
  -x LD_LIBRARY_PATH=$LD_LIBRARY_PATH \
  $HOME/tools/nccl-tests/build/all_gather_perf -f 2

# Larger buffers to better fill the pipe
mpirun -np 2 \
  -H 192.168.200.12:1,192.168.200.13:1 \
  --mca plm_rsh_agent "ssh -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no" \
  -x LD_LIBRARY_PATH=$LD_LIBRARY_PATH \
  $HOME/tools/nccl-tests/build/all_gather_perf -b 16G -e 16G -f 2
