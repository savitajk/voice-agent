"""
calendar_tool.py

A MOCK calendar tool: an in-memory set of already-booked dates,
standing in for a real Google Calendar API call.

check_availability/book_slot use the same signature a real calendar
integration would, so swapping in Google Calendar later only requires
changing what's inside these functions, not how callers use them.
"""

# Pretend these dates are already fully booked at the clinic.
_MOCK_BOOKED_DATES = {
    "July 20, 2026",
    "July 21, 2026",
    "August 1, 2026",
}


def check_availability(date_str: str) -> dict:
    """
    Checks whether a given date is available for booking.

    Returns a dict: {"available": bool, "date": str}
    """
    is_available = date_str not in _MOCK_BOOKED_DATES

    return {
        "available": is_available,
        "date": date_str,
    }


def book_slot(date_str: str) -> dict:
    """
    'Books' a slot by adding it to our booked dates set.
    Returns confirmation info.
    """
    _MOCK_BOOKED_DATES.add(date_str)
    return {
        "confirmed": True,
        "date": date_str,
    }