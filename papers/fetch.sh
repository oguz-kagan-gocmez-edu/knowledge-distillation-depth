#!/usr/bin/env bash
# Download the papers listed in papers/README.md from arXiv into this folder.
# The PDFs are not in the repository: most arXiv licenses do not allow redistribution.
set -euo pipefail
cd "$(dirname "$0")"
while read -r id name; do
  out="${name}_${id}.pdf"
  [ -f "$out" ] || curl -fsSL -o "$out" "https://arxiv.org/pdf/${id}"
  echo "$out"
done <<'LIST'
1406.2283 eigen2014
1812.11941 alhashim2018_densedepth
1903.03273 wofk2019_fastdepth
2105.06143 hu2021_kd
2401.10891 yang2024_depth_anything
2607.17099 xue2026_depthart
LIST
