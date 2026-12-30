Compute total revenue from /workspace/sales.csv and write /workspace/summary.json.

Rules:
- Include only rows whose trimmed status (case-insensitive) equals "completed".
- Normalize region names by trimming whitespace and lowercasing.
- Round each region total and grand_total to 2 decimal places.
- Output JSON with exact top-level keys:
  {
    "by_region": {"east": ..., "north": ..., "south": ...},
    "grand_total": ...
  }
