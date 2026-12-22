import duckdb

con = duckdb.connect("data/transit.duckdb", read_only=True)

print("1. One row of the fact table")
print(con.sql("SELECT * FROM fact_fare_transactions WHERE tap_id = 3167421").df().T)

print("\n2. Join the fact table to two dimensions")
print(con.sql("""
    SELECT a.agency_name, r.mode, count(*) AS taps, sum(f.fare_paid) AS revenue
    FROM fact_fare_transactions f
    JOIN dim_route r ON f.route_id = r.route_id
    JOIN dim_transit_agency a ON f.agency_id = a.agency_id
    WHERE f.date BETWEEN '2026-03-01' AND '2026-03-31'
    GROUP BY a.agency_name, r.mode
    ORDER BY revenue DESC
""").df())

print("\n3. Settlement for March 2026")
print(con.sql("""
    SELECT agency_id, gross_fare_value, collected_from_riders, transfer_reimbursement, fare_cap_discount
    FROM mart_settlement
    WHERE month = '2026-03-01'
    ORDER BY agency_id
""").df().T)