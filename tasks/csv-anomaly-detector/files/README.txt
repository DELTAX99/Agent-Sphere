Detect sensor anomalies from /workspace/sensors.csv and write /workspace/anomalies.json.

Rules:
- Group readings by `sensor_id`.
- For each sensor, compute the arithmetic mean and sample standard deviation (`statistics.stdev`).
- Flag every reading where `abs(value - mean) > 2 * stdev` (skip sensors with stdev == 0).
- Write a JSON array of objects with keys `sensor_id` (str), `timestamp` (str), and `value` (float),
  sorted ascending by `(sensor_id, timestamp)`.
