"""
manager_access.py - Demo sign-in for the manager console.

DEMO ONLY
---------
Managers unlock the console with one shared passcode (MANAGER_PASSCODE in
the .env file) and type their name, which is recorded on every decision.
This is NOT real authentication: everyone shares the same secret, and the
name is not verified. A production system needs a real identity provider
(for example Supabase Auth or the bank's single sign-on) with a manager role
checked on every action. The console calls only is_manager_passcode(), so
that is the one place to swap in real sign-in later.
"""

from __future__ import annotations

import hmac
import os


def manager_passcode_configured() -> bool:
    """OUTPUT: True if MANAGER_PASSCODE is set (the console stays locked otherwise)."""
    return bool(os.getenv("MANAGER_PASSCODE"))


def is_manager_passcode(entered: str) -> bool:
    """
    INPUT:  entered - what the person typed
    OUTPUT: True only if it matches MANAGER_PASSCODE

    hmac.compare_digest takes the same time whether the first or the last
    character is wrong, so the passcode cannot be guessed by timing replies.
    """
    expected = os.getenv("MANAGER_PASSCODE")
    if not expected:
        return False
    return hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8"))
