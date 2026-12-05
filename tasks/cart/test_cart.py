from cart import discount, subtotal, total


def test_subtotal_counts_every_item():
    assert subtotal([("pen", 1000, 2), ("book", 25000, 1)]) == 27000


def test_no_discount_below_1000_rupees():
    assert discount(99999) == 0


def test_discount_starts_at_exactly_1000_rupees():
    assert discount(100000) == 10000


def test_flat50_takes_50_rupees_off():
    assert total([("book", 25000, 1)], coupon="FLAT50") == 20000


def test_unknown_coupon_is_ignored():
    assert total([("book", 25000, 1)], coupon="BOGUS") == 25000


def test_total_never_negative():
    assert total([("sticker", 1000, 1)], coupon="FLAT50") == 0
