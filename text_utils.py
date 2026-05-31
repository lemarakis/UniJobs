import hashlib


def sha256_text(s: str | None) -> str:
    if s is None:
        s = ""
    b = s.encode("utf-8", errors="ignore")
    return hashlib.sha256(b).hexdigest()


