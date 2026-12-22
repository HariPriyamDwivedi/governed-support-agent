from support_agent.ratelimit import RateLimiter


def test_window_slides_and_old_customers_are_forgotten():
    now = [0.0]
    limiter = RateLimiter(2, clock=lambda: now[0])
    assert [limiter.allow("a") for _ in range(3)] == [True, True, False]
    now[0] = 61
    assert limiter.allow("b")
    assert "a" not in limiter._hits
    assert limiter.allow("a")
