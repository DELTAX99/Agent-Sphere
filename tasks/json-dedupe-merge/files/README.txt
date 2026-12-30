Merge /workspace/users_a.json and /workspace/users_b.json into /workspace/merged_users.json.

Rules:
- Normalize every email by stripping surrounding whitespace and lowercasing.
- Deduplicate records by normalized email, keeping the record with the latest ISO-8601 `updated_at` timestamp.
- Write the normalized email in the output record.
- Sort the output JSON array ascending by `email`.
