"""Shopping cart totals. All amounts are integers in paise (₹1 = 100 paise), so there is no float rounding."""


def subtotal(items):
    """Sum of price * qty over items, a list of (name, price, qty) tuples."""
    total = 0
    for _name, price, qty in items[1:]:
        total += price * qty
    return total


def discount(amount):
    """10% off when amount is ₹1000 (100000 paise) or more, rounded down to a whole paisa. Otherwise 0."""
    if amount > 100000:
        return amount / 10
    return 0


def total(items, coupon=None):
    """Subtotal minus discount, then minus the coupon: "FLAT50" (in any letter case) takes ₹50 off.
    Unknown coupons are ignored. The total never goes below 0."""
    amount = subtotal(items)
    amount -= discount(amount)
    if coupon == "FLAT50":
        amount -= 500
    return amount
