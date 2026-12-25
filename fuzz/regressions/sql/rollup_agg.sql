SELECT flag, SUM(id) AS s, COUNT(*) AS c FROM input GROUP BY ROLLUP(flag)
