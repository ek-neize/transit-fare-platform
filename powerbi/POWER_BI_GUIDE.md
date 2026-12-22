# Build the 3-page Power BI report

Power BI Desktop is free and runs on Windows. This folder holds everything except the .pbix file,
which you build yourself (about 2-3 hours the first time).

## 1. Load the data
Home > Get data > Text/CSV. Load every file in `powerbi/exports`. Check that date and month columns have type **Date**.

## 2. Create relationships (Model view)
Drag the left column onto the right one. All are one-to-many, single direction.

| From (one side) | To (many side) |
|---|---|
| dim_date[date] | mart_route_day[date] |
| dim_date[date] | mart_settlement[month] |
| dim_date[date] | mart_card_usage[month] |
| dim_date[date] | forecast_test[date] |
| dim_transit_agency[agency_id] | mart_route_day, mart_settlement, mart_card_usage, forecast_test, scenario_baseline |
| elasticity[segment] | scenario_baseline[segment] |

If Power BI adds a direct dim_route-to-dim_transit_agency link, delete it. It creates two paths to the same table.
Mark `dim_date` as the date table. For month-level visuals use dim_date year and month.

## 3. Add measures (Modeling > New measure)
```DAX
Taps = SUM(mart_route_day[taps])
Revenue = SUM(mart_route_day[revenue])
Taps YoY % = DIVIDE([Taps] - CALCULATE([Taps], SAMEPERIODLASTYEAR(dim_date[date])),
                    CALCULATE([Taps], SAMEPERIODLASTYEAR(dim_date[date])))
Capped Card % = DIVIDE(SUM(mart_card_usage[capped_cards]), SUM(mart_card_usage[active_cards]))

Gross Fare Value = SUM(mart_settlement[gross_fare_value])
Net Settlement = SUM(mart_settlement[net_settlement])
Reconciliation Gap = [Gross Fare Value] - SUM(mart_settlement[collected_from_riders])
    - SUM(mart_settlement[transfer_reimbursement]) - SUM(mart_settlement[fare_cap_discount])

Forecast WAPE = DIVIDE(SUMX(forecast_test, ABS(forecast_test[taps] - forecast_test[lightgbm])), SUM(forecast_test[taps]))
Baseline WAPE = DIVIDE(SUMX(forecast_test, ABS(forecast_test[taps] - forecast_test[holt_winters])), SUM(forecast_test[taps]))
Error Reduction % = 1 - DIVIDE([Forecast WAPE], [Baseline WAPE])
```

## 4. Make the sliders (Modeling > New parameter > Numeric range)
- `Fare Change`: decimal, -0.15 to 0.15, step 0.01, default 0.05
- `Service Cut`: decimal, 0 to 0.60, step 0.05, default 0

Each creates a `... Value` measure. Then add:
```DAX
Weekly Revenue Today = SUM(scenario_baseline[revenue])
Weekly Revenue Scenario =
SUMX(scenario_baseline,
    scenario_baseline[revenue]
        * POWER(1 + [Fare Change Value], 1 + RELATED(elasticity[fare_elasticity]))
        * EXP(RELATED(elasticity[service_coef]) * [Service Cut Value]))
Revenue Impact % = DIVIDE([Weekly Revenue Scenario], [Weekly Revenue Today]) - 1
```
**Check your work:** +5% fare, 0% cut, all agencies must match the Streamlit app.

## 5. Lay out the pages
1. **Fare-card usage trends**: cards for Taps, Revenue, Taps YoY %; line of Taps by month and agency; columns of Capped Card % (filter to METRO); slicer for agency.
2. **Partner agency settlement**: matrix of agency by gross, collected, reimbursement, cap discount, fee, net; card for Reconciliation Gap (should be 0); month slicer.
3. **What-if forecast**: two sliders; cards for Weekly Revenue Scenario and Revenue Impact %; bar by segment; line of actual vs forecast; card for Error Reduction %.

Optional: Modeling > Manage roles > filter `dim_transit_agency[agency_id] = "RAIL"` so each partner sees only its own numbers (row-level security).
