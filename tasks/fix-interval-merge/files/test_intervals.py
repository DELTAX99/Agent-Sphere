from intervals import merge_intervals


def test_unsorted_and_touching() -> None:
    assert merge_intervals([(3, 5), (1, 3), (8, 10)]) == [(1, 5), (8, 10)]
