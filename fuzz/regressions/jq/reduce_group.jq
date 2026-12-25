group_by(.k) | map({k: .[0].k, n: length})
