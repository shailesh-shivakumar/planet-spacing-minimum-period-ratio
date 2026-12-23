#!/bin/zsh
# Download arXiv source tarballs and metadata for the prediction papers (W7).
cd "$(dirname $0)/raw"
for id in 1304.3341 1412.6230 1405.2259 1705.07138 2102.08066 2011.03053 2007.06745 2409.03852 1112.0337 1807.10835 2010.14675 2112.05337 2205.06250; do
  mkdir -p src_$id
  [ -s src_$id.tar ] || curl -s -L -m 300 -A "Mozilla/5.0 research-script" -o src_$id.tar "https://arxiv.org/e-print/$id"
  echo "$id $(file -b src_$id.tar | cut -c1-60)"
  sleep 3
done
curl -s -m 120 "http://export.arxiv.org/api/query?id_list=1304.3341,1412.6230,1405.2259,1705.07138,2102.08066,2011.03053,2007.06745,2409.03852,1112.0337,1807.10835,2010.14675,2112.05337,2205.06250&max_results=20" > arxiv_meta.xml
echo done
