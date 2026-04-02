import pandas as pd
from pathlib import Path


# Path to the CSV file
DATA_PATH = Path(__file__).parent.parent / "data" / "campaign_performance.csv"


def load_campaign_data() -> pd.DataFrame:
    """Load the full campaign dataset."""
    return pd.read_csv(DATA_PATH)

def get_campaign_data(
    brand_area: str = None,
    quarter: str = None,
    tactic: str = None
) -> pd.DataFrame:
    """
    Filter campaign data by any combination of brand_area, quarter, tactic.
    Returns matching rows as a DataFrame.
    """
    df = load_campaign_data()

    if brand_area:
        df = df[df["brand_area"] == brand_area]
    if quarter:
        df = df[df["quarter"] == quarter]
    if tactic:
        df = df[df["tactic"] == tactic]

    return df

def calculate_metrics(df: pd.DataFrame) -> list[dict]:
    """
    Calculate key metrics for each tactic in the given data.
    Groups by tactic and computes ROI, CTR, conversion rate, cost per conversion.
    """
    results = []

    grouped = df.groupby("tactic").agg({
        "spend": "sum",
        "revenue": "sum",
        "impressions": "sum",
        "clicks": "sum",
        "conversions": "sum"
    }).reset_index()

    for _, row in grouped.iterrows():
        results.append({
            "tactic": row["tactic"],
            "spend": round(row["spend"], 2),
            "revenue": round(row["revenue"], 2),
            "impressions": int(row["impressions"]),
            "clicks": int(row["clicks"]),
            "conversions": int(row["conversions"]),
            "roi": round(row["revenue"] / row["spend"], 2) if row["spend"] > 0 else 0,
            "ctr": round(row["clicks"] / row["impressions"], 4) if row["impressions"] > 0 else 0,
            "conversion_rate": round(row["conversions"] / row["clicks"], 4) if row["clicks"] > 0 else 0,
            "cost_per_conversion": round(row["spend"] / row["conversions"], 2) if row["conversions"] > 0 else 0,
        })

    return results

def compare_specialties(specialty_a: str, specialty_b: str, quarter: str) -> dict:
    """
    Side-by-side comparison of two specialties in a given quarter.
    Returns metrics for both so the LLM can analyze differences.
    """
    data_a = get_campaign_data(brand_area=specialty_a, quarter=quarter)
    data_b = get_campaign_data(brand_area=specialty_b, quarter=quarter)

    return {
        specialty_a: calculate_metrics(data_a),
        specialty_b: calculate_metrics(data_b),
    }

def calculate_roi_trend(brand_area: str, tactic: str = None) -> list[dict]:
    """
    Show how ROI changes across quarters for a specialty (and optionally a specific tactic).
    Useful for spotting which tactics are stable vs volatile.
    """
    df = get_campaign_data(brand_area=brand_area, tactic=tactic)

    results = []
    for quarter in sorted(df["quarter"].unique()):
        q_data = df[df["quarter"] == quarter]
        metrics = calculate_metrics(q_data)
        results.append({
            "quarter": quarter,
            "metrics": metrics
        })

    return results