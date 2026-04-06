from tools.data_tools import get_campaign_data, calculate_metrics, calculate_roi_stability, calculate_roi_trend
from models.schemas import AnalyticsResult


def run_analytics(specialties: list[str], quarters: list[str] = None, tactics: list[str] = None, spend_shift_pct: float = None) -> list[dict]:
    
    results = []

    # Case 1: Two specialties do side-by-side comparison 
    if len(specialties) == 2 and quarters:
        for q in quarters:
            # Get metrics for each specialty
            for specialty in specialties:
                # get_campaign_data, calculate_metrics in data_tools.py
                data = get_campaign_data(brand_area=specialty, quarter=q)
                metrics = calculate_metrics(data)
                result = AnalyticsResult(
                    specialty=specialty,
                    quarter=q,
                    metrics=metrics
                )
                results.append(result.model_dump())

            # Extra added to fix an case that was failing: compute spend shift so the LLM doesn't have to do math
            first = specialties[0]
            first_data = get_campaign_data(brand_area=first, quarter=q)
            first_metrics = calculate_metrics(first_data)
            metrics_dicts = [m.model_dump() for m in first_metrics]

            # Calculate 20% of TOTAL spend, find worst and best tactic
            total_spend = sum(m["spend"] for m in metrics_dicts)
            shift_pct = (spend_shift_pct or 20) / 100
            shift_amount = round(total_spend * shift_pct, 2)
            worst = min(metrics_dicts, key=lambda x: x["roi"])
            best = max(metrics_dicts, key=lambda x: x["roi"])

            # Extra added to fix an case that was failing: Build a pre-formatted recommendation the LLM can use directly
            results.append({
                "spend_shift_analysis": {
                    "specialty": first,
                    "shift_percent": spend_shift_pct or 20,
                    "shift_amount": shift_amount,
                    "worst_tactic": f"{worst['tactic']} (ROI: {worst['roi']}, spend: {worst['spend']})",
                    "best_tactic": f"{best['tactic']} (ROI: {best['roi']}, spend: {best['spend']})",
                    "recommendation": f"Shift ${shift_amount} ({int(spend_shift_pct or 20)}% of total) from {worst['tactic']} (lowest ROI: {worst['roi']}) to {best['tactic']} (highest ROI: {best['roi']})"
                }
            })
    

    # Case 2: One specialt and multiple quarters 
    elif len(specialties) == 1 and quarters and len(quarters) > 1:
        specialty = specialties[0]

        # Compute ROI variance across quarters to measure stability
        stability = calculate_roi_stability(specialty, quarters)
        top_two = stability[:2]
        stability_answer = {
            "top_tactics": [top_two[0]["tactic"], top_two[1]["tactic"]],
            "reason": f"Lowest ROI variance across quarters: "
                      f"{top_two[0]['tactic']} ({top_two[0]['variance']}), "
                      f"{top_two[1]['tactic']} ({top_two[1]['variance']})"
        }
        results.append({"stability_analysis": stability, "stability_answer": stability_answer})

        # Compute trend data showing how each tactic performs across quarters
        trend = calculate_roi_trend(specialty)
        results.append({"trend_analysis": trend})

        # Also include per-quarter metrics for context
        for q in quarters:
            data = get_campaign_data(brand_area=specialty, quarter=q)
            metrics = calculate_metrics(data)
            result = AnalyticsResult(
                specialty=specialty,
                quarter=q,
                metrics=metrics
            )
            results.append(result.model_dump())

    # Case 3: one specialty, one or no quarter
    else:
        for specialty in specialties:
            if quarters:
                for q in quarters:
                    data = get_campaign_data(brand_area=specialty, quarter=q)
                    # Filter to specific tactics if mentioned in the query
                    if tactics:
                        data = data[data["tactic"].isin(tactics)]
                    metrics = calculate_metrics(data)
                    result = AnalyticsResult(
                        specialty=specialty,
                        quarter=q,
                        metrics=metrics
                    )
                    results.append(result.model_dump())
            else:
                # No quarter specified = analyze all quarters combined
                data = get_campaign_data(brand_area=specialty)
                if tactics:
                    data = data[data["tactic"].isin(tactics)]
                metrics = calculate_metrics(data)
                result = AnalyticsResult(
                    specialty=specialty,
                    quarter=None,
                    metrics=metrics
                )
                results.append(result.model_dump())

    return results