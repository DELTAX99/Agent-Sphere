from limiter import SlidingWindowLimiter


def test_boundary_and_rejected_requests() -> None:
    lim = SlidingWindowLimiter(max_requests=2, window_seconds=10.0)
    assert lim.allow(0.0) is True
    assert lim.allow(5.0) is True
    assert lim.allow(6.0) is False
    # At t=10.0, request at t=0.0 has expired (10.0 - 0.0 >= 10.0).
    assert lim.allow(10.0) is True
