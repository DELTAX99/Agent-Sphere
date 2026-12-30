Reconcile /workspace/inventory.yaml against /workspace/orders.csv and write /workspace/reconciled.json.

Rules:
- inventory.yaml maps SKU -> starting integer stock quantity (missing SKUs start at 0).
- orders.csv lists columns `sku,qty`; sum all ordered quantities per SKU.
- For every SKU appearing in either file:
  - remaining[sku] = max(0, stock - ordered)
  - If ordered > stock, include backordered[sku] = ordered - stock (omit SKUs with 0 backorder).
- Output JSON with exact top-level keys `remaining` and `backordered`.
