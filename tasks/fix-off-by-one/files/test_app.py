from app import paginate


def test_first_page() -> None:
    assert paginate([1, 2, 3, 4, 5], page=1, per_page=2) == [1, 2]


def test_second_page() -> None:
    assert paginate([1, 2, 3, 4, 5], page=2, per_page=2) == [3, 4]
