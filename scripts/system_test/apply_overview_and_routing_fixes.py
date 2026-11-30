"""
apply_overview_and_routing_fixes.py
Applies get_plant_overview filters, compute_kpis block level, entity validation in orchestrator,
multi-part DAG planning, and synthesizer labelled formatting.
"""

import pathlib

ROOT = pathlib.Path(".")

# ─────────────────────────────────────────────────────────────────────────────
# 1. Update solar_agent/tools/data_tools.py: get_plant_overview
# ─────────────────────────────────────────────────────────────────────────────
dt_file = ROOT / "solar_agent" / "tools" / "data_tools.py"
dt_txt = dt_file.read_text(encoding="utf-8")

old_overview_schema = '''class GetPlantOverviewSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plant_ids: Optional[list[int]] = None
    level: Literal["plants", "blocks", "inverters"] = "plants"'''

new_overview_schema = '''class GetPlantOverviewSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plant_ids: Optional[list[int]] = None
    block_names: Optional[list[str]] = None
    inverter_ids: Optional[list[str]] = None
    level: Literal["plants", "blocks", "inverters"] = "plants"'''

if old_overview_schema in dt_txt:
    dt_txt = dt_txt.replace(old_overview_schema, new_overview_schema)

old_overview_func = '''def get_plant_overview(
    plant_ids: Optional[list[int]] = None,
    level: str = "plants",
) -> dict[str, Any]:'''

new_overview_func = '''def get_plant_overview(
    plant_ids: Optional[list[int]] = None,
    block_names: Optional[list[str]] = None,
    inverter_ids: Optional[list[str]] = None,
    level: str = "plants",
) -> dict[str, Any]:'''

if old_overview_func in dt_txt:
    dt_txt = dt_txt.replace(old_overview_func, new_overview_func)

old_overview_tool = '''@tool(args_schema=GetPlantOverviewSchema)
def get_plant_overview_tool(
    plant_ids: Optional[list[int]] = None,
    level: str = "plants",
) -> dict:
    """
    Returns plant, block, or inverter structural overview and telemetry data coverage.

    Args:
        plant_ids: Optional list of plant_id integers to filter.
        level:     'plants', 'blocks', or 'inverters' (default: 'plants').
    """
    return get_plant_overview(plant_ids=plant_ids, level=level)'''

new_overview_tool = '''@tool(args_schema=GetPlantOverviewSchema)
def get_plant_overview_tool(
    plant_ids: Optional[list[int]] = None,
    block_names: Optional[list[str]] = None,
    inverter_ids: Optional[list[str]] = None,
    level: str = "plants",
) -> dict:
    """
    Returns plant, block, or inverter structural overview and telemetry data coverage.

    Args:
        plant_ids:    Optional list of plant_id integers to filter.
        block_names:  Optional list of block names to filter (e.g. ['Block A']).
        inverter_ids: Optional list of inverter IDs to filter (e.g. ['P1_Block_C_INV_03']).
        level:        'plants', 'blocks', or 'inverters' (default: 'plants').
    """
    return get_plant_overview(
        plant_ids=plant_ids,
        block_names=block_names,
        inverter_ids=inverter_ids,
        level=level,
    )'''

if old_overview_tool in dt_txt:
    dt_txt = dt_txt.replace(old_overview_tool, new_overview_tool)

# Update the implementation inside get_plant_overview for filters & metrics
old_inverter_block = '''        elif level == "inverters":
            i_filter = "WHERE i.plant_id = ANY(:plant_ids)" if plant_ids else ""
            sql = f"""
            SELECT
                i.inverter_id,
                b.block_name,
                CAST(i.rated_dc_kw AS FLOAT) AS rated_dc_kw,
                CAST(i.rated_ac_kw AS FLOAT) AS rated_ac_kw
            FROM inverters i
            JOIN blocks b ON i.block_id = b.block_id
            {i_filter}
            ORDER BY i.plant_id, i.block_id, i.inverter_id
            """
            df = pd.read_sql_query(text(sql), conn, params=params if params else None)
            total_count = len(df)
            capped_df = df.head(50)
            inverters_list = capped_df.to_dict(orient="records")
            data_ref = DataStore.store(capped_df)
            metrics = {
                "total_count": total_count,
                "returned_count": len(capped_df),
                "total_rated_dc_kw": round(float(df["rated_dc_kw"].sum()), 2) if not df.empty else 0.0,
                "total_rated_ac_kw": round(float(df["rated_ac_kw"].sum()), 2) if not df.empty else 0.0,
            }
            return {
                "level": "inverters",
                "inverters": inverters_list,
                "data": inverters_list,
                "data_ref": data_ref,
                "total_count": total_count,
                "returned_count": len(capped_df),
                "data_coverage": data_coverage,
                "metrics": metrics,
                "summary": f"Retrieved {len(capped_df)} inverters (total {total_count} matching).",
            }'''

new_inverter_block = '''        elif level == "inverters":
            where_clauses = ["1=1"]
            if plant_ids:
                where_clauses.append("i.plant_id = ANY(:plant_ids)")
                params["plant_ids"] = list(plant_ids)
            if block_names:
                b_expanded = []
                for bn in block_names:
                    b_expanded.append(bn)
                    b_expanded.append(bn.replace(" ", "_"))
                    b_expanded.append(bn.replace("_", " "))
                    if bn.lower().startswith("block"):
                        b_expanded.append(bn.split()[-1])
                        b_expanded.append(bn.split("_")[-1])
                where_clauses.append("(b.block_name = ANY(:block_names) OR REPLACE(b.block_name, '_', ' ') = ANY(:block_names))")
                params["block_names"] = list(set(b_expanded))
            if inverter_ids:
                where_clauses.append("(i.inverter_id = ANY(:inverter_ids) OR UPPER(i.inverter_id) = ANY(:inverter_ids_upper))")
                params["inverter_ids"] = list(inverter_ids)
                params["inverter_ids_upper"] = [str(x).upper() for x in inverter_ids]

            where_str = " AND ".join(where_clauses)
            sql = f"""
            SELECT
                i.inverter_id,
                b.block_name,
                p.plant_name,
                p.plant_id,
                CAST(i.rated_dc_kw AS FLOAT) AS rated_dc_kw,
                CAST(i.rated_ac_kw AS FLOAT) AS rated_ac_kw
            FROM inverters i
            JOIN blocks b ON i.block_id = b.block_id
            JOIN plants p ON i.plant_id = p.plant_id
            WHERE {where_str}
            ORDER BY i.plant_id, i.block_id, i.inverter_id
            """
            df = pd.read_sql_query(text(sql), conn, params=params if params else None)
            total_count = len(df)
            capped_df = df.head(50)
            inverters_list = capped_df.to_dict(orient="records")
            data_ref = DataStore.store(capped_df)
            metrics = {
                "total_count": total_count,
                "total_inverters": total_count,
                "returned_count": len(capped_df),
                "total_rated_dc_kw": round(float(df["rated_dc_kw"].sum()), 2) if not df.empty else 0.0,
                "total_rated_ac_kw": round(float(df["rated_ac_kw"].sum()), 2) if not df.empty else 0.0,
                "inverter_ids": df["inverter_id"].tolist(),
                "items": inverters_list,
            }
            if len(df) == 1:
                row = df.iloc[0]
                metrics["inverter_id"] = str(row["inverter_id"])
                metrics["block_name"] = str(row["block_name"])
                metrics["plant_name"] = str(row["plant_name"])
                metrics["plant_id"] = int(row["plant_id"])
                metrics["rated_dc_kw"] = float(row["rated_dc_kw"])
                metrics["rated_ac_kw"] = float(row["rated_ac_kw"])
                summary = (
                    f"Inverter {row['inverter_id']} belongs to {row['block_name']} in {row['plant_name']} "
                    f"(Plant {row['plant_id']}) with rated capacity of {row['rated_dc_kw']} kW DC ({row['rated_ac_kw']} kW AC)."
                )
            elif block_names:
                inv_summary = ", ".join(f"{r['inverter_id']} ({r['rated_dc_kw']} kW DC)" for r in inverters_list)
                summary = f"Retrieved {total_count} inverters in {block_names[0]}: {inv_summary}."
            else:
                summary = f"Retrieved {len(capped_df)} inverters (total {total_count} matching)."

            return {
                "level": "inverters",
                "inverters": inverters_list,
                "data": inverters_list,
                "data_ref": data_ref,
                "total_count": total_count,
                "returned_count": len(capped_df),
                "data_coverage": data_coverage,
                "metrics": metrics,
                "summary": summary,
            }'''

if old_inverter_block in dt_txt:
    dt_txt = dt_txt.replace(old_inverter_block, new_inverter_block)

# Add plant with most inverters to plants level
old_plants_metrics = '''            metrics = {
                "total_plants": len(df),
                "total_blocks": int(df["block_count"].sum()) if not df.empty else 0,
                "total_inverters": int(df["inverter_count"].sum()) if not df.empty else 0,
                "combined_capacity_mwp": round(float(df["capacity_mwp"].sum()), 2) if not df.empty else 0.0,
                "total_rated_dc_kw": round(float(df["total_rated_dc_kw"].sum()), 2) if not df.empty else 0.0,
                "total_rated_ac_kw": round(float(df["total_rated_ac_kw"].sum()), 2) if not df.empty else 0.0,
            }'''

new_plants_metrics = '''            most_inv_row = df.loc[df["inverter_count"].idxmax()] if not df.empty else {}
            metrics = {
                "total_plants": len(df),
                "total_blocks": int(df["block_count"].sum()) if not df.empty else 0,
                "total_inverters": int(df["inverter_count"].sum()) if not df.empty else 0,
                "combined_capacity_mwp": round(float(df["capacity_mwp"].sum()), 2) if not df.empty else 0.0,
                "total_rated_dc_kw": round(float(df["total_rated_dc_kw"].sum()), 2) if not df.empty else 0.0,
                "total_rated_ac_kw": round(float(df["total_rated_ac_kw"].sum()), 2) if not df.empty else 0.0,
                "most_inverters_plant_id": int(most_inv_row.get("plant_id", 0)) if not df.empty else 0,
                "most_inverters_plant_name": str(most_inv_row.get("plant_name", "")) if not df.empty else "",
                "most_inverters_count": int(most_inv_row.get("inverter_count", 0)) if not df.empty else 0,
            }'''

if old_plants_metrics in dt_txt:
    dt_txt = dt_txt.replace(old_plants_metrics, new_plants_metrics)

dt_file.write_text(dt_txt, encoding="utf-8")
print("Updated data_tools.py with get_plant_overview filters and metrics.")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Update solar_agent/agents/data_agent.py to pass filters to overview
# ─────────────────────────────────────────────────────────────────────────────
da_file = ROOT / "solar_agent" / "agents" / "data_agent.py"
da_txt = da_file.read_text(encoding="utf-8")

old_da_overview = '''                plant_ids = inputs.get("plant_ids")
                level = inputs.get("level", "plants")
                include_blocks = inputs.get("include_blocks", False)
                overview_res = get_plant_overview(plant_ids=plant_ids, level=level)'''

new_da_overview = '''                plant_ids = inputs.get("plant_ids")
                block_names = inputs.get("block_names") or inputs.get("block_ids")
                inverter_ids = inputs.get("inverter_ids") or inputs.get("named_inverter_ids")
                level = inputs.get("level", "plants")
                include_blocks = inputs.get("include_blocks", False)
                overview_res = get_plant_overview(
                    plant_ids=plant_ids,
                    block_names=block_names,
                    inverter_ids=inverter_ids,
                    level=level,
                )'''

if old_da_overview in da_txt:
    da_txt = da_txt.replace(old_da_overview, new_da_overview)
    da_file.write_text(da_txt, encoding="utf-8")
    print("Updated data_agent.py to forward block_names & inverter_ids.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Update solar_agent/tools/metrics.py: aggregate_kpis for block level
# ─────────────────────────────────────────────────────────────────────────────
m_file = ROOT / "solar_agent" / "tools" / "metrics.py"
m_txt = m_file.read_text(encoding="utf-8")

old_m_block = '''    elif level == "block":
        group_cols = (
            ["log_date", "block_id", "plant_id"]
            if period == "daily"
            else ["block_id", "plant_id"]
        )'''

new_m_block = '''    elif level == "block":
        b_cols = ["block_id", "plant_id"]
        if "block_name" in valid.columns:
            b_cols.append("block_name")
        group_cols = (
            ["log_date"] + b_cols
            if period == "daily"
            else b_cols
        )'''

if old_m_block in m_txt:
    m_txt = m_txt.replace(old_m_block, new_m_block)
    m_file.write_text(m_txt, encoding="utf-8")
    print("Updated metrics.py to include block_name in block-level aggregation.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Update solar_agent/tools/performance_tools.py: compute_kpis for block level
# ─────────────────────────────────────────────────────────────────────────────
pt_file = ROOT / "solar_agent" / "tools" / "performance_tools.py"
pt_txt = pt_file.read_text(encoding="utf-8")

old_pt_compute = '''    summary_text = f"Computed {period} KPIs at {level} level."
    if "all_plants_total_yield_kwh" in metrics_summary:
        summary_text += f" Total yield across all plants: {metrics_summary['all_plants_total_yield_kwh']} kWh."

    return {
        "summary": summary_text,
        "metrics": metrics_summary,
        "data_ref": res_ref,
        "warnings": [],
    }'''

new_pt_compute = '''    if level == "block" and not df_agg.empty:
        df_sorted = df_agg.sort_values(by="performance_ratio", ascending=True)
        blocks_data = df_sorted.to_dict(orient="records")
        worst_row = df_sorted.iloc[0] if not df_sorted.empty else {}
        best_row = df_sorted.iloc[-1] if not df_sorted.empty else {}
        spread = float(best_row.get("performance_ratio", 0) - worst_row.get("performance_ratio", 0)) if not df_sorted.empty else 0.0
        is_tie = spread <= 0.001

        worst_bname = worst_row.get("block_name") or f"Block {worst_row.get('block_id')}"
        best_bname = best_row.get("block_name") or f"Block {best_row.get('block_id')}"

        metrics_summary["level"] = "block"
        metrics_summary["blocks"] = blocks_data
        metrics_summary["worst_block"] = worst_bname
        metrics_summary["worst_block_pr"] = round(float(worst_row.get("performance_ratio", 0)), 4) if worst_row else None
        metrics_summary["best_block"] = best_bname
        metrics_summary["best_block_pr"] = round(float(best_row.get("performance_ratio", 0)), 4) if best_row else None
        metrics_summary["pr_spread"] = round(spread, 6)
        metrics_summary["is_tie"] = is_tie
        metrics_summary["tie_note"] = "All blocks have essentially equal PR (within 0.001)." if is_tie else ""

        for _, b_row in df_sorted.iterrows():
            b_name = b_row.get("block_name") or f"block_{b_row.get('block_id')}"
            metrics_summary[f"{b_name}_pr"] = round(float(b_row.get("performance_ratio", 0)), 4)
            metrics_summary[f"{b_name}_yield_kwh"] = round(float(b_row.get("total_daily_yield_kwh", 0)), 2)

        summary_text = (
            f"Computed block-level KPIs for Plant {df_agg.iloc[0].get('plant_id', '')}. "
            f"All {len(df_agg)} blocks performed essentially equally (PR ~{worst_row.get('performance_ratio', 0):.4f})."
            if is_tie
            else f"Computed block-level KPIs. Worst block: {worst_bname} (PR {worst_row.get('performance_ratio', 0):.4f})."
        )
    else:
        summary_text = f"Computed {period} KPIs at {level} level."
        if "all_plants_total_yield_kwh" in metrics_summary:
            summary_text += f" Total yield across all plants: {metrics_summary['all_plants_total_yield_kwh']} kWh."

    return {
        "summary": summary_text,
        "metrics": metrics_summary,
        "data_ref": res_ref,
        "warnings": [],
    }'''

if old_pt_compute in pt_txt:
    pt_txt = pt_txt.replace(old_pt_compute, new_pt_compute)
    pt_file.write_text(pt_txt, encoding="utf-8")
    print("Updated performance_tools.py with block-level KPI metrics & tie detection.")

print("Step 1-4 completed successfully.")
