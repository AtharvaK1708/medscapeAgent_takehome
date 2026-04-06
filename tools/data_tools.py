import pandas as pd
from pathlib import Path
from models.schemas import TacticMetrics

# Path to the CSV file
DATA_PATH = Path(__file__).parent.parent / "data" / "campaign_performance.csv"


def load_campaign_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)

# Filter campaign data by any combination of brand_area, quarter, tactic. Returns matching rows as a DataFrame.
def get_campaign_data(
    brand_area: str = None,
    quarter: str = None,
    tactic: str = None
) -> pd.DataFrame:
    
    df = load_campaign_data()

    if brand_area:
        df = df[df["brand_area"] == brand_area]
    if quarter:
        df = df[df["quarter"] == quarter]
    if tactic:
        df = df[df["tactic"] == tactic]

    return df


# Calculate key metrics for each tactic in the given data
# Groups by tactic and computes ROI, CTR, conversion rate, cost per conversion.
def calculate_metrics(df: pd.DataFrame) -> list[dict]:
    
    results = []
    
    # Group rows by tactic and sum up the raw numbers
    grouped = df.groupby("tactic").agg({
        "spend": "sum",
        "revenue": "sum",
        "impressions": "sum",
        "clicks": "sum",
        "conversions": "sum"
    }).reset_index()

    # For each tactic, compute derived metrics and validate through Pydantic
    for _, row in grouped.iterrows():
        results.append(TacticMetrics(
            tactic=row["tactic"],
            spend=round(row["spend"], 2),
            revenue=round(row["revenue"], 2),
            impressions=int(row["impressions"]),
            clicks=int(row["clicks"]),
            conversions=int(row["conversions"]),
            roi=round(row["revenue"] / row["spend"], 2) if row["spend"] > 0 else 0,
            ctr=round(row["clicks"] / row["impressions"], 4) if row["impressions"] > 0 else 0,
            conversion_rate=round(row["conversions"] / row["clicks"], 4) if row["clicks"] > 0 else 0,
            cost_per_conversion=round(row["spend"] / row["conversions"], 2) if row["conversions"] > 0 else 0,
        ))

    return results


# Show how metrics change across quarters for a specialty
def calculate_roi_trend(brand_area: str, tactic: str = None) -> list[dict]:
    df = get_campaign_data(brand_area=brand_area, tactic=tactic)

    results = []
    for quarter in sorted(df["quarter"].unique()):
        q_data = df[df["quarter"] == quarter]
        metrics = calculate_metrics(q_data)
        results.append({
            "quarter": quarter,
            "metrics": [m.model_dump() for m in metrics]
        })

    return results

# Calculate ROI stability (variance) for each tactic across quarters.
# Lower variance = more stable. Results are sorted most stable first.
def calculate_roi_stability(brand_area: str, quarters: list[str]) -> list[dict]:
    # Collect ROI per tactic per quarter
    tactic_rois = {}

    for q in quarters:
        data = get_campaign_data(brand_area=brand_area, quarter=q)
        for _, row in data.iterrows():
            tactic = row["tactic"]
            roi = round(row["revenue"] / row["spend"], 2) if row["spend"] > 0 else 0

            if tactic not in tactic_rois:
                tactic_rois[tactic] = []
            tactic_rois[tactic].append(roi)

    # Compute average ROI and variance for each tactic
    results = []
    for tactic, rois in tactic_rois.items():
        avg_roi = round(sum(rois) / len(rois), 2)
        variance = round(sum((r - avg_roi) ** 2 for r in rois) / len(rois), 4)
        results.append({
            "tactic": tactic,
            "rois_by_quarter": dict(zip(quarters, rois)),
            "avg_roi": avg_roi,
            "variance": variance
        })

    # Sort by variance ascending — most stable first
    results.sort(key=lambda x: x["variance"])
    return results