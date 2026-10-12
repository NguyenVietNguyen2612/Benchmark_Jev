#!/usr/bin/env bash
# setup_repos.sh - Clone the 4 Jev-like open-source model repositories

set -e

mkdir -p repos

echo "Cloning Jev-like repositories..."

if [ ! -d "repos/laya" ]; then
    git clone https://github.com/NandhaKishorM/laya repos/laya
fi

if [ ! -d "repos/kev" ]; then
    git clone https://github.com/jaredpalmer/kev repos/kev
fi

if [ ! -d "repos/NanoJev" ]; then
    git clone https://github.com/TianyuCodings/NanoJev repos/NanoJev
fi

if [ ! -d "repos/SemIf-OpenJev" ]; then
    git clone https://github.com/TheoLeeCJ/SemIf-OpenJev repos/SemIf-OpenJev
fi

echo "All 4 repositories are ready in repos/"
