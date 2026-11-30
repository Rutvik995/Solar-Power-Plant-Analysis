from solar_agent.db.connection import get_sync_engine
from sqlalchemy import text
import pandas as pd

engine = get_sync_engine()
with engine.connect() as conn:
    print('--- Plants ---')
    print(pd.read_sql(text('SELECT plant_id, plant_name, capacity_mwp FROM plants ORDER BY plant_id'), conn))
    
    print('\n--- Inverter counts per plant (H2) ---')
    print(pd.read_sql(text('SELECT plant_id, COUNT(*) as inv_cnt FROM inverters GROUP BY plant_id ORDER BY inv_cnt DESC'), conn))

    print('\n--- Inverters in Block A of Plant 1 (A4) ---')
    print(pd.read_sql(text("""
        SELECT i.inverter_id, b.block_name, i.rated_dc_kw, i.rated_ac_kw
        FROM inverters i
        JOIN blocks b ON i.block_id = b.block_id
        WHERE i.plant_id = 1 AND (b.block_name = 'Block A' OR b.block_name = 'Block_A' OR b.block_name = 'A')
        ORDER BY i.inverter_id
    """), conn))

    print('\n--- Inverter P1_Block_C_INV_03 (G2) ---')
    print(pd.read_sql(text("""
        SELECT i.inverter_id, b.block_name, p.plant_name, i.rated_dc_kw, i.rated_ac_kw
        FROM inverters i
        JOIN blocks b ON i.block_id = b.block_id
        JOIN plants p ON i.plant_id = p.plant_id
        WHERE i.inverter_id = 'P1_Block_C_INV_03'
    """), conn))

    print('\n--- Worst block in Plant 4 in September (B5) ---')
    print(pd.read_sql(text("""
        SELECT b.block_name, 
               SUM(dit.total_daily_yield_kwh) as yield_kwh,
               SUM(inv.rated_dc_kw * dwt.total_solar_radiation_kwh_m2) as exp_yield_kwh,
               SUM(dit.total_daily_yield_kwh) / NULLIF(SUM(inv.rated_dc_kw * dwt.total_solar_radiation_kwh_m2), 0) as pr
        FROM daily_inverter_telemetry dit
        JOIN inverters inv ON dit.inverter_id = inv.inverter_id
        JOIN blocks b ON inv.block_id = b.block_id
        JOIN daily_weather_telemetry dwt ON dit.log_date = dwt.log_date AND dit.plant_id = dwt.plant_id
        WHERE dit.plant_id = 4 AND dit.log_date BETWEEN '2026-09-01' AND '2026-09-30'
        GROUP BY b.block_id, b.block_name
        ORDER BY pr ASC
    """), conn))

    print('\n--- Plant 3 in September (H1: capacity, PR, soiling, faults) ---')
    # Plant 3 capacity
    p3_cap = pd.read_sql(text("SELECT capacity_mwp FROM plants WHERE plant_id = 3"), conn)
    print("Capacity MWp:", p3_cap.iloc[0]['capacity_mwp'])

    # Plant 3 September PR & Yield
    p3_pr = pd.read_sql(text("""
        SELECT SUM(dit.total_daily_yield_kwh) as yield_kwh,
               SUM(inv.rated_dc_kw * dwt.total_solar_radiation_kwh_m2) as exp_yield_kwh,
               SUM(dit.total_daily_yield_kwh) / NULLIF(SUM(inv.rated_dc_kw * dwt.total_solar_radiation_kwh_m2), 0) as pr
        FROM daily_inverter_telemetry dit
        JOIN inverters inv ON dit.inverter_id = inv.inverter_id
        JOIN daily_weather_telemetry dwt ON dit.log_date = dwt.log_date AND dit.plant_id = dwt.plant_id
        WHERE dit.plant_id = 3 AND dit.log_date BETWEEN '2026-09-01' AND '2026-09-30'
    """), conn)
    print("PR & Yield:", p3_pr)

    # Plant 3 Soiling loss in September
    p3_soiling = pd.read_sql(text("""
        SELECT SUM(dit.total_daily_yield_kwh * (1.0 / NULLIF(dwt.soiling_ratio, 0) - 1.0)) as soiling_loss_kwh,
               SUM(dit.total_daily_yield_kwh * (1.0 / NULLIF(dwt.soiling_ratio, 0) - 1.0)) / NULLIF(SUM(dit.total_daily_yield_kwh), 0) * 100 as soiling_loss_pct
        FROM daily_inverter_telemetry dit
        JOIN daily_weather_telemetry dwt ON dit.log_date = dwt.log_date AND dit.plant_id = dwt.plant_id
        WHERE dit.plant_id = 3 AND dit.log_date BETWEEN '2026-09-01' AND '2026-09-30'
    """), conn)
    print("Soiling:", p3_soiling)

    # Plant 3 Faults in September
    p3_faults = pd.read_sql(text("""
        SELECT COUNT(*) as fault_count
        FROM daily_inverter_telemetry dit
        WHERE dit.plant_id = 3 AND dit.log_date BETWEEN '2026-09-01' AND '2026-09-30'
          AND (dit.inverter_status_code IN (2, 3, 4, 5) OR dit.total_daily_yield_kwh = 0)
    """), conn)
    print("Faults count:", p3_faults.iloc[0]['fault_count'])
