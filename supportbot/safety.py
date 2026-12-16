"""
safety.py - Spots sensitive issues and hides personal numbers.

WHAT THIS FILE DOES
-------------------
Some requests must never be handled by the chatbot alone: suspected fraud,
a stolen card, a formal complaint, a customer in distress, and so on.
This file:
  1. Lists those SENSITIVE CATEGORIES, each with a severity (how urgent it
     is) and a pre-approved safety message for the customer.
  2. detect_sensitive(): finds a category with keyword rules ("regular
     expressions"). These rules run BEFORE the AI model and the AI cannot
     overrule them, so a red flag is never missed because the AI misread it.
  3. mask_pii(): hides card numbers, account numbers, phone numbers, email
     addresses, and PINs/passwords before a conversation is stored in a
     ticket or shown to a manager. ("PII" = personally identifiable information.)

A request in one of these categories becomes a support ticket that a
manager must approve before a specialist acts on it (see tickets.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# How urgent each severity is: the manager's deadline for a decision.
SEVERITY_SLA_HOURS = {"critical": 1, "high": 4, "normal": 24}


@dataclass(frozen=True)
class SensitiveCategory:
    """
    key      - internal name, e.g. "fraud"
    label    - name shown to people, e.g. "Suspected fraud"
    severity - "critical", "high", or "normal"
    patterns - keyword rules that detect it (lowercase text is searched)
    guidance - the fixed, pre-approved message the customer sees at once,
               while the ticket waits for a manager
    """

    key: str
    label: str
    severity: str
    patterns: tuple[str, ...]
    guidance: str


# Checked in this order and the FIRST match wins, so the most urgent come first.
# (\b means "word boundary"; \w* means "any word ending", so "scam" also
# matches "scammed"; (a|b) means "a or b"; ? means "optional".)
CATEGORIES: tuple[SensitiveCategory, ...] = (
    SensitiveCategory(
        "vulnerable_customer",
        "Customer in distress",
        "critical",
        (r"\b(suicid\w*|kill myself|end my life|want to die|harm myself|self[- ]harm)\b",),
        "I'm really sorry you're going through this. If you are in danger or thinking about harming yourself, "
        "please call your local emergency number now, or call or text 988 (the Suicide & Crisis Lifeline in the US) "
        "to talk to someone straight away. I've asked our specialist support team to reach out to you as well.",
    ),
    SensitiveCategory(
        "fraud",
        "Suspected fraud",
        "critical",
        (
            r"\b(fraud\w*|scam\w*|unauthori[sz]ed|chargeback|identity theft)\b",
            r"\bsuspicious (transaction|charge|payment|activity|login)s?\b",
            r"\bdispute (a|this|that|the|my|these) (charge|transaction|payment)s?\b",
            r"\b(raise|open|file|start) a dispute\b",
            r"\b(didn'?t|did not) (make|authori[sz]e|recogni[sz]e) (this|that|these|a|the)\b",
            r"\bdon'?t recogni[sz]e (this|that|these|a|the)\b",
        ),
        "Please freeze your card in the Northstar app now (Cards > Freeze card) and call our 24/7 fraud line on "
        "1-800-555-0137. Never share your PIN, password, or one-time codes with anyone, including anyone who says "
        "they are from Northstar.",
    ),
    SensitiveCategory(
        "lost_or_stolen",
        "Lost or stolen card or device",
        "critical",
        (
            r"\b(lost|stolen|missing)\s+(my\s+)?(card|phone|wallet|checkbook)\b",
            r"\b(card|phone|wallet)\s+(was|has been|got|is)\s+(lost|stolen|missing)\b",
            r"\bsomeone stole\b",
        ),
        "Please freeze your card in the Northstar app now (Cards > Freeze card) and call our 24/7 card line on "
        "1-800-555-0142. If your phone is missing, also remove it under Profile > Devices from another device.",
    ),
    SensitiveCategory(
        "account_security",
        "Account security",
        "critical",
        (
            r"\b(lock|freeze|block)\s+(my\s+)?(account|card)\b",
            r"\b(hacked|compromised|account takeover)\b",
            r"\bsomeone (else )?(has )?(logged|signed|got) in(to)?\b",
        ),
        "If you think someone else can get into your account, change your password now, remove any devices you "
        "don't recognize under Profile > Devices, and call our 24/7 fraud line on 1-800-555-0137.",
    ),
    SensitiveCategory(
        "complaint",
        "Formal complaint",
        "high",
        (
            r"\b(make|file|raise|lodge|register) an? (formal )?complaint\b",
            r"\bi (want|would like|wish) to complain\b",
            r"\b(ombudsman|lawyer|attorney|legal action|sue you|take you to court)\b",
        ),
        "I'm sorry we've let you down. I've passed your complaint to our team: we acknowledge complaints within "
        "2 business days and resolve most within 15 business days.",
    ),
    SensitiveCategory(
        "financial_hardship",
        "Financial hardship",
        "high",
        (
            r"\b(can'?t|cannot|unable to) (afford|pay|make|keep up)\b.*\b(payment|loan|mortgage|bill|rent|card|debt)s?\b",
            r"\b(financial hardship|lost my job|laid off|bankrupt\w*|debt collectors?|behind on (my )?payments?)\b",
        ),
        "Thank you for telling us. You're not alone, and it's best to talk to us before a payment is missed. A "
        "specialist can go through options such as a temporary payment reduction or a payment holiday.",
    ),
    SensitiveCategory(
        "bereavement",
        "Bereavement",
        "high",
        (r"\b(passed away|has died|died|death of|deceased|bereavement|funeral)\b",),
        "I'm very sorry for your loss. Our bereavement team will guide you through what's needed, one step at a time, "
        "and there's no rush.",
    ),
    SensitiveCategory(
        "privacy_request",
        "Privacy request",
        "normal",
        (
            r"\b(delete|erase|remove) (all )?my (personal )?(data|information|details)\b",
            r"\b(data breach|gdpr|ccpa)\b",
            r"\bcopy of (all )?(my|the) (personal )?(data|information)\b",
        ),
        "Our privacy team handles requests like this and replies within 30 days.",
    ),
    SensitiveCategory(
        "investment_advice",
        "Personal investment advice",
        "normal",
        (
            r"\b(should i invest|what should i invest|portfolio advice)\b",
            r"\brecommend (a|an|me|some) (stock|fund|share|investment|crypto)\w*\b",
            r"\bwhich (stock|fund|share|crypto)\w* should i\b",
        ),
        "I can't give personal investment advice, but a licensed adviser can talk through your goals with you.",
    ),
    SensitiveCategory(
        "human_request",
        "Asked for a person",
        "normal",
        (
            r"\b(talk|speak|connect me|chat)\s+(to|with)\s+(a\s+|an\s+|someone|somebody)?\s*(real\s+)?"
            r"(human|person|agent|specialist|manager|representative|advisor|adviser)\b",
            r"\b(real person|human agent|live agent)\b",
        ),
        "Of course. I'll pass our conversation to the team.",
    ),
)

# Used when the AI model flags a request as sensitive but no rule matched.
OTHER_CATEGORY = SensitiveCategory(
    "other",
    "Needs a specialist",
    "high",
    (),
    "This needs one of our specialists, so I'll pass our conversation to the team.",
)

CATEGORY_BY_KEY = {category.key: category for category in (*CATEGORIES, OTHER_CATEGORY)}


def detect_sensitive(message: str) -> str | None:
    """
    INPUT:  message - the customer's text, e.g. "Someone stole my card"
    OUTPUT: the category key (e.g. "lost_or_stolen"), or None if nothing sensitive was found
    """
    normalized = message.casefold().replace("’", "'")
    for category in CATEGORIES:
        if any(re.search(pattern, normalized) for pattern in category.patterns):
            return category.key
    return None


def get_category(key: str) -> SensitiveCategory:
    """INPUT: a category key.  OUTPUT: its details (unknown keys become "other")."""
    return CATEGORY_BY_KEY.get(key, OTHER_CATEGORY)


# ---------------------------------------------------------------------------
# HIDING PERSONAL NUMBERS (PII masking)
# ---------------------------------------------------------------------------
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# A PIN, password, or code, followed by its value: "my pin is 1234", "otp: 889911".
_SECRET = re.compile(
    r"\b(pin|password|passcode|otp|one[- ]time (?:pass)?code|security code|verification code|cvv|cvc)"
    r"(\s*(?:is|was|:|=)?\s*)([^\s,;]+)",
    flags=re.IGNORECASE,
)
# Any run of digits (with spaces, dashes, dots, or brackets between them),
# e.g. a card number "4111 1111 1111 1234" or a phone number "(555) 010-2030".
_NUMBER_RUN = re.compile(r"(?<![\w$])\+?\d[\d\s().-]{5,}\d(?![\w])")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def mask_pii(text: str) -> str:
    """
    Hide personal details in a piece of text.

    INPUT:  text - e.g. "My card 4111 1111 1111 1234 was charged, my PIN is 4321"
    OUTPUT: e.g. "My card [number ending 1234] was charged, my PIN is [removed]"

    Numbers with 7 or more digits keep only their last 4 digits (enough for a
    specialist to recognize the account); PINs, passwords, and codes are
    removed completely; email addresses become "[email]". Dates such as
    2026-09-25 and money amounts such as $1,500 are kept.
    """
    text = _EMAIL.sub("[email]", text)
    text = _SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}[removed]", text)

    def mask_number(match: re.Match[str]) -> str:
        value = match.group(0)
        digits = re.sub(r"\D", "", value)
        if len(digits) < 7 or _DATE.fullmatch(value.strip()):
            return value
        return f"[number ending {digits[-4:]}]"

    return _NUMBER_RUN.sub(mask_number, text)
