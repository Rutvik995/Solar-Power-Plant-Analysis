"""
Performance Analysis Tools.

Pure Python tools operating on DataStore references.
These tools use the base KPIs from metrics.py and provide aggregated analysis,
ranking, period comparisons, and trending.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import pandas as pd

from solar_agent.graph.data_store import DataStore
from solar_agent.tools import metrics as m

logger = logging.getLogger(__name__)


def compute_kpis(
    data_ref: str,
    level: Literal["inverter", "block", "plant"] = "plant",
    period: Literal["daily", "total"] = "total",
) -> dict[str, Any]:
    """
    Compute all KPIs and aggregate to the requested level/period.

    Args:
        data_ref: Key in DataStore pointing to the raw fetched telemetry DataFrame.
        level:    Aggregation level (inverter, block, or plant).
        period:   Aggregation period (daily or total).

    Returns:
        Structured dict with summary, data_ref (to the new result DF), and warnings.
    """
    df = DataStore.get_or_load(data_ref)
    if df is None:
        return {"summary": "Error: data not found in store.", "metrics": {}, "warnings": ["Data missing"]}
    if df.empty:
        return {"summary": "No data available to compute KPIs.", "metrics": {}, "warnings": ["Empty DataFrame"]}

    # Compute all row-level KPIs first
    df_kpi = m.compute_all_kpis(df)
    
    if period in ("all", "month", "monthly", "overall"):
        period = "total"
    if level not in ("inverter", "block", "plant"):
        level = "plant"

    # Aggregate
    df_agg = m.aggregate_kpis(df_kpi, level=level, period=period)

    # Store result and return ref
    res_ref = DataStore.store(df_agg)
    
    # Generate a lightweight summary dict for the LLM
    metrics_summary = {}
    if not df_agg.empty:
        if len(df_agg) == 1:
            row = df_agg.iloc[0]
            pid = row.get("plant_id")
            tot_y = round(float(row.get("total_daily_yield_kwh", 0)), 2)
            exp_y = round(float(row.get("expected_yield_kwh", 0)), 2)
            pr = round(float(row.get("performance_ratio", float("nan"))), 4)
            metrics_summary = {
                "performance_ratio": pr,
                "total_yield_kwh": tot_y,
                "expected_yield_kwh": exp_y,
                "all_plants_total_yield_kwh": tot_y,
                "all_plants_expected_yield_kwh": exp_y,
            }
            if pd.notna(pid):
                metrics_summary[f"plant_{int(pid)}_total_yield_kwh"] = tot_y
                metrics_summary[f"plant_{int(pid)}_expected_yield_kwh"] = exp_y
                metrics_summary[f"plant_{int(pid)}_performance_ratio"] = pr
        else:
            for _, row in df_agg.iterrows():
                pid = row.get("plant_id")
                if pd.notna(pid):
                    pid = int(pid)
                else:
                    pid = "unknown"
                metrics_summary[f"plant_{pid}_performance_ratio"] = round(float(row.get("performance_ratio", float("nan"))), 4)
                metrics_summary[f"plant_{pid}_total_yield_kwh"] = round(float(row.get("total_daily_yield_kwh", 0)), 2)
                if "expected_yield_kwh" in row:
                    metrics_summary[f"plant_{pid}_expected_yield_kwh"] = round(float(row.get("expected_yield_kwh", 0)), 2)
            if "performance_ratio" in df_agg.columns:
                metrics_summary["performance_ratio"] = round(float(df_agg["performance_ratio"].mean()), 4)
            if "total_daily_yield_kwh" in df_agg.columns:
                tot_all = round(float(df_agg["total_daily_yield_kwh"].sum()), 2)
                metrics_summary["total_yield_kwh"] = tot_all
                metrics_summary["all_plants_total_yield_kwh"] = tot_all
            if "expected_yield_kwh" in df_agg.columns:
                exp_all = round(float(df_agg["expected_yield_kwh"].sum()), 2)
                metrics_summary["expected_yield_kwh"] = exp_all
                metrics_summary["all_plants_expected_yield_kwh"] = exp_all

    if level == "block" and not df_agg.empty:
        df_sorted = df_agg.sort_values(by="performance_ratio", ascending=True)
        blocks_data = df_sorted.to_dict(orient="records")
        worst_row = df_sorted.iloc[0]
        best_row = df_sorted.iloc[-1]
        spread = float(best_row["performance_ratio"] - worst_row["performance_ratio"])
        is_tie = spread <= 0.001

        worst_bname = str(worst_row.get("block_name") or f"Block {worst_row.get('block_id')}")
        best_bname = str(best_row.get("block_name") or f"Block {best_row.get('block_id')}")

        metrics_summary["level"] = "block"
        metrics_summary["blocks"] = blocks_data
        metrics_summary["worst_block"] = worst_bname
        metrics_summary["worst_block_pr"] = round(float(worst_row["performance_ratio"]), 4)
        metrics_summary["best_block"] = best_bname
        metrics_summary["best_block_pr"] = round(float(best_row["performance_ratio"]), 4)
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
    }


def rank_entities(
    data_ref: str,
    metric: str = "performance_ratio",
    ascending: bool = False,
    top_n: int = 10,
) -> dict[str, Any]:
    """
    Rank entities (rows) in the provided DataFrame based on a specific metric.

    Args:
        data_ref: Key in DataStore to the aggregated DataFrame (e.g. from compute_kpis).
        metric:   Column name to rank by.
        ascending: True for worst-first, False for best-first.
        top_n:    Number of top (or bottom) results to return.
    """
    df = DataStore.get_or_load(data_ref)
    if df is None or df.empty:
        return {"summary": "No data to rank.", "warnings": ["Empty/missing data"]}

    if metric not in df.columns:
        return {"summary": f"Metric '{metric}' not found.", "warnings": [f"Missing column: {metric}"]}

    df_ranked = df.sort_values(by=metric, ascending=ascending).head(top_n)
    res_ref = DataStore.store(df_ranked)

    # Tie rule for lowest/highest rankings:
    # If the top N values are within 0.1 point of each other, they are essentially equal and don't pick by name order.
    vals = df_ranked[metric].dropna().tolist()
    is_tie = False
    tie_note = ""
    metrics = {"ranked_count": len(df_ranked)}

    if len(vals) >= 2:
        v_max = max(vals)
        v_min = min(vals)
        spread = v_max - v_min
        # For ratio values (e.g. PR in 0..1), 0.1 percentage point is 0.001. For percentage or absolute, threshold is 0.1.
        thresh = 0.001 if max(abs(v_max), abs(v_min)) <= 1.0 else 0.1
        if spread <= thresh:
            is_tie = True
            tie_note = (
                f"The top {len(vals)} values are within 0.1 point of each other "
                f"({v_min:.4f} to {v_max:.4f}) and are essentially equal; "
                "they should not be picked or ranked by name order."
            )
            metrics["is_tie"] = True
            metrics["tie_spread"] = round(float(spread), 6)
            metrics["tie_note"] = tie_note

    summary = (
        f"The top {len(df_ranked)} entities by {metric} are essentially equal (all within 0.1 point of each other)."
        if is_tie
        else f"Ranked top {len(df_ranked)} by {metric} ({'ascending' if ascending else 'descending'})."
    )

    return {
        "summary": summary,
        "data_ref": res_ref,
        "metrics": metrics,
        "warnings": [],
    }


def compare_periods(
    ref_current: str,
    ref_baseline: str,
    join_cols: list[str],
    metrics_to_compare: list[str] = ["performance_ratio", "total_daily_yield_kwh"],
) -> dict[str, Any]:
    """
    Compare metrics between two periods (e.g., this month vs last month) for the same entities.
    
    Args:
        ref_current:  DataStore key for the current period aggregated DF.
        ref_baseline: DataStore key for the baseline period aggregated DF.
        join_cols:    Columns to join on (e.g. ['inverter_id']).
        metrics_to_compare: Metrics to calculate absolute and % differences for.
    """
    df_curr = DataStore.get_or_load(ref_current)
    df_base = DataStore.get_or_load(ref_baseline)

    if df_curr is None or df_base is None or df_curr.empty or df_base.empty:
        return {"summary": "Missing data for comparison.", "warnings": ["Data missing"]}
        
    df_merged = pd.merge(
        df_curr, df_base, on=join_cols, suffixes=("_curr", "_base")
    )
    
    if df_merged.empty:
        return {"summary": "No overlapping entities to compare.", "warnings": ["Empty intersection"]}

    for m in metrics_to_compare:
        c_curr, c_base = f"{m}_curr", f"{m}_base"
        if c_curr in df_merged.columns and c_base in df_merged.columns:
            df_merged[f"{m}_diff_abs"] = df_merged[c_curr] - df_merged[c_base]
            # Avoid division by zero
            base_safe = df_merged[c_base].replace(0, pd.NA)
            df_merged[f"{m}_diff_pct"] = (df_merged[f"{m}_diff_abs"] / base_safe) * 100

    res_ref = DataStore.store(df_merged)
    return {
        "summary": f"Compared {len(df_merged)} entities across periods.",
        "data_ref": res_ref,
        "warnings": [],
    }


def trend_analysis(
    data_ref: str,
    metric: str = "performance_ratio",
    window_days: int = 7,
) -> dict[str, Any]:
    """
    Calculate rolling averages to identify trends over time.

    Args:
        data_ref: Key to a daily aggregated DataFrame. Must contain 'log_date'.
        metric:   Metric to calculate trend for.
        window_days: Size of the rolling window.
    """
    df = DataStore.get_or_load(data_ref)
    if df is None or df.empty:
        return {"summary": "No data for trend analysis.", "warnings": ["Empty/missing data"]}
        
    if "log_date" not in df.columns or metric not in df.columns:
        return {"summary": "Missing log_date or metric column.", "warnings": ["Missing columns"]}

    # Sort by date
    df = df.sort_values(by="log_date")
    
    # Calculate rolling mean (assuming one row per date; if multiple groups, need to groupby)
    # Check if there are other grouping columns (like plant_id, block_id, inverter_id)
    group_cols = [c for c in ["plant_id", "block_id", "inverter_id"] if c in df.columns]
    
    if group_cols:
        df[f"{metric}_rolling_{window_days}d"] = (
            df.groupby(group_cols)[metric]
            .transform(lambda x: x.rolling(window_days, min_periods=1).mean())
        )
    else:
        df[f"{metric}_rolling_{window_days}d"] = df[metric].rolling(window_days, min_periods=1).mean()

    res_ref = DataStore.store(df)
    return {
        "summary": f"Calculated {window_days}-day rolling average for {metric}.",
        "data_ref": res_ref,
        "warnings": [],
    }
