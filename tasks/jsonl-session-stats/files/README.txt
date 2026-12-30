Aggregate /workspace/events.jsonl into /workspace/stats.json.

Each line of events.jsonl is a JSON object with:
  user_id, session_id, duration_ms, status ("ok" or "error")

Write a JSON object mapping each `user_id` to:
  {
    "sessions": <number of distinct session_id values>,
    "total_duration_ms": <integer sum of duration_ms>,
    "error_rate": <errors / total_events for that user, rounded to 4 decimal places>
  }
