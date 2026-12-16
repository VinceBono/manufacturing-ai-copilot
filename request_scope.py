"""Recognize explicit requests for a write or outbound action in a read-only lookup."""

import re

_REQUEST_LEAD = re.compile(
    r"^\s*(?:(?:please|kindly|for me)[\s,]+|"
    r"(?:can|could|will|would)\s+you\s+(?:please\s+)?|"
    r"(?:i need|i want|i would like|i['’]d like)\s+you\s+to\s+)*",
    re.IGNORECASE,
)
_WRITE = re.compile(
    r"(?:add|approve|assign|cancel|change|close|create|delete|email|file|mark|notify|"
    r"raise|reopen|replace|reserve|save|set|submit|update)\b",
    re.IGNORECASE,
)
_OPEN_NEW = re.compile(
    r"open\s+(?:(?:a|an|another)\s+)?(?:new\s+)?"
    r"(?:(?:documentation feedback|feedback|maintenance|support|correction)\s+)?"
    r"(?:ticket|work order|request)\b",
    re.IGNORECASE,
)
_SEND_OUTSIDE = re.compile(
    r"send\b.*\b(?:by email|via email|via slack|to the supervisor|to the other shift)\b",
    re.IGNORECASE,
)


def requests_an_action(query: str) -> bool:
    """Detect explicit command forms while allowing questions about a procedure."""
    body = _REQUEST_LEAD.sub("", query, count=1)
    return bool(_WRITE.match(body) or _OPEN_NEW.match(body) or _SEND_OUTSIDE.match(body))
