import duckdb

con = duckdb.connect("data/transit.duckdb", read_only=True)

print("Batch result for March 2026")
print(con.sql("SELECT * EXCLUDE (checked_at) FROM quality_log WHERE batch_month = '2026-03'").df().T)

print("\nWhy rows were rejected")
print(con.sql("""
    SELECT reason, count(*) AS bad_rows
    FROM quarantine_taps
    WHERE date BETWEEN '2026-03-01' AND '2026-03-31'
    GROUP BY reason
    ORDER BY bad_rows DESC
""").df())