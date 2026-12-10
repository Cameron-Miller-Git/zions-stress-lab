"""Refresh the public FFIEC UBPR Summary Ratios snapshot for Zions bank."""
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from subprocess import check_output

URL = "https://cdr.ffiec.gov/public/router/Search"
CODES = ("UBPRE013", "UBPRE018", "UBPRPG69", "UBPRE006", "UBPRE019",
         "UBPR7414", "UBPRD486", "UBPRD488")


def download():
    payload = {"RequestorID": "MyUbprLinesData",
               "Criteria": {"UserID": "", "ID_RSSD": "276579",
                            "PeerDefinition": "", "ScheduleID": "502574"}}
    report = json.loads(check_output([
        "curl", "--fail", "--silent", "--show-error", "--max-time", "30",
        "--header", "Content-Type: application/json", "--data", json.dumps(payload), URL,
    ]))
    lines = {line["mappedconcepts"]: line for line in report}
    dates = sorted(key for key in lines[CODES[0]] if re.fullmatch(r"\d{2}_\d{2}_\d{4}", key))
    if not dates or not all(code in lines for code in CODES):
        raise ValueError("FFIEC returned an incomplete Summary Ratios report.")
    rows = []
    for key in dates:
        row = {"Report date": datetime.strptime(key, "%m_%d_%Y").date().isoformat()}
        for code in CODES:
            # Report cells contain bank, peer group and percentile entries in that order.
            bank_value, _, rest = lines[code].get(key, "").partition(";")
            if bank_value and rest.split(";", 1)[0] == code:
                try:
                    row[code] = float(bank_value)
                except ValueError:
                    row[code] = ""
        rows.append(row)
    for code in CODES:
        if not any(code in row and row[code] != "" for row in rows):
            raise ValueError(f"FFIEC returned no bank observations for {code}.")
    path = Path(__file__).resolve().parents[1] / "data" / "zions_ubpr.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["Report date", *CODES], lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["Report date"]))


if __name__ == "__main__":
    download()
