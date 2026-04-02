from tools.data_tools import get_campaign_data, calculate_metrics, compare_specialties, calculate_roi_trend


def run_analytics(specialties: list[str], quarters: list[str] = None, tactics: list[str] = None) -> dict:
    """
    The Analytics Agent's main function.
    
    Takes parameters extracted from the user's query and figures out
    what kind of analysis to run:
    - Single specialty analysis
    - Cross-specialty comparison
    - Trend analysis (when multiple quarters are involved)
    
    Returns a dict with all computed results.
    """
    results = {}

    # --- Case 1: Comparing two specialties ---
    if len(specialties) == 2 and quarters:
        for q in quarters:
            comparison = compare_specialties(specialties[0], specialties[1], q)
            results[f"comparison_{q}"] = comparison

    # --- Case 2: Trend analysis (multiple quarters, one specialty) ---
    elif len(specialties) == 1 and quarters and len(quarters) > 1:
        specialty = specialties[0]

        if tactics:
            for tactic in tactics:
                trend = calculate_roi_trend(specialty, tactic)
                results[f"trend_{specialty}_{tactic}"] = trend
        else:
            trend = calculate_roi_trend(specialty)
            results[f"trend_{specialty}"] = trend

    # --- Case 3: Simple analysis (one specialty, one or no quarter) ---
    else:
        for specialty in specialties:
            if quarters:
                for q in quarters:
                    data = get_campaign_data(brand_area=specialty, quarter=q)
                    metrics = calculate_metrics(data)
                    results[f"{specialty}_{q}"] = metrics
            else:
                # All quarters combined
                data = get_campaign_data(brand_area=specialty)
                metrics = calculate_metrics(data)
                results[f"{specialty}_all"] = metrics

    return results