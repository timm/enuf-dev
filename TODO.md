# TODO

- [x] Clusters then rules. Index tree cut at depth 2, 3, 4 gives 4, 8, 16
      clusters; one short rule (top 4 or 8 bins) per cluster. `exact.py`.
      Result, 20 random moot/classify files, median auc / acc:
      forest 85 / 80; one rule per class 79 / 68; 4 clusters 65 / 63;
      8 clusters 68 / 64; 16 clusters 71 / 62. No win: clusters are
      built from x only, so their class mix is often impure.
- [ ] Rules inside clusters. Same clusters, but score bins for class k
      using only that cluster's rows, so a bin's weight can differ by
      region. Tests whether missing interactions are the wall.
