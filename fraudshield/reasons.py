"""Turn feature values into sentences a reviewer can act on."""

import math


def describe(name, v):
    yes = v >= 0.5
    if name == "amount":
        return f"The payment is for ₹{v:,.0f}"
    if name == "amount_vs_usual":
        return f"The amount is {math.exp(v):.1f} times this customer's typical payment"
    if name == "spend_24h_vs_usual":
        return f"Total sent in 24 hours is {math.exp(v):.1f} times a typical payment"
    if name == "sends_1h":
        return f"Earlier payments in the last hour: {v:.0f}"
    if name == "minutes_since_last":
        return (f"The previous payment was {v:.0f} minutes earlier" if v < 120
                else f"The previous payment was {v / 60:.0f} hours earlier" if v < 2880
                else f"The previous payment was {v / 1440:.0f} days earlier")
    if name == "hour":
        return f"It was made at {int(v):02d}:{int(v % 1 * 60):02d}"
    if name == "same_hour_share":
        return f"{v:.0%} of this customer's payments happen around this hour"
    if name == "new_payee":
        return "This customer has never paid this payee before" if yes else "This customer has paid this payee before"
    if name == "new_device":
        return "The phone has never been used by this customer" if yes else "The phone has been used before"
    if name == "device_age_days":
        return "The phone was first used within the last day" if v < 1 else f"The phone was first used {v:.0f} days ago"
    if name == "new_city":
        return "The customer has not paid from this city before" if yes else "The customer has paid from this city before"
    if name == "is_collect":
        return "It is a collect request, which scammers often use" if yes else "The customer started the payment"
    if name == "payee_is_merchant":
        return "The payee is a merchant" if yes else "The payee is a personal account"
    if name == "payee_age_days":
        return ("The payee has no earlier payments" if v == 0
                else "The payee first received money within the last day" if v < 1
                else f"The payee has been receiving money for {v:.0f} days")
    if name == "payee_new_senders_24h":
        return f"First-time senders to this payee in the last 24 hours: {v:.0f}"
    if name == "history":
        return f"Payments seen from this customer so far: {v:.0f}"
    raise KeyError(name)
