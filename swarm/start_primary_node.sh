#!/bin/bash
IP_ADDR_0=$(ip -o -4 addr show enp1s0f0np0 | awk '{print $4}' | cut -d/ -f1)
IP_ADDR_1=$(ip -o -4 addr show enp1s0f1np1 | awk '{print $4}' | cut -d/ -f1)

docker swarm init --advertise-addr $IP_ADDR_0 $IP_ADDR_1