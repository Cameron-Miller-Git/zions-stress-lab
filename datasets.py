"""Bundled public data and source metadata."""
from pathlib import Path
import pandas as pd
from forecasting import parse_dates

DATA = Path(__file__).parent / "data"
FED = "https://www.federalreserve.gov/supervisionreg/dfa-stress-tests-2026.htm"
FFIEC = "https://cdr.ffiec.gov/public/PWS/DownloadBulkData.aspx"
UBPR_REPORT = "https://cdr.ffiec.gov/public/Reports/UbprReport.html?rptid=283&idrssd=276579&rptCycleIds=154,152,151,150,145"
LABELS = {
    "UBPRE013": "Net income / average assets (%)",
    "UBPRE018": "Net interest margin, tax-equivalent (%)",
    "UBPRPG69": "Pre-provision net revenue / average assets, tax-equivalent (%)",
    "UBPRE006": "Credit loss provision / average assets (%)",
    "UBPRE019": "Net loan and lease losses / average loans and leases (%)",
    "UBPR7414": "Loans and leases 90+ days past due or nonaccrual (%)",
    "UBPRD486": "Leverage ratio (%)",
    "UBPRD488": "Total capital ratio (%)",
}


def bank_snapshot():
    return pd.read_csv(DATA / "zions_ubpr.csv").rename(columns=LABELS)


def fed_paths():
    labels = {
        "Historical": "Historic_Domestic",
        "Baseline": "Supervisory_Baseline_Domestic",
        "Severely adverse": "Supervisory_Severely_Adverse_Domestic",
    }
    frames = {}
    for label, filename in labels.items():
        frame = pd.read_csv(DATA / f"{filename}.csv")
        frame.index = pd.DatetimeIndex(parse_dates(frame.pop("Date")), name="Quarter")
        frames[label] = frame.drop(columns="Scenario Name").sort_index()
    return frames.pop("Historical"), frames
