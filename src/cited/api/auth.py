import hashlib
import hmac
import json
from dataclasses import dataclass

from cited.config import Settings

ANONYMOUS_FINGERPRINT = "anonymous"
OPEN_GROUP = "all"


class AuthConfigError(RuntimeError):
    """API_KEYS / ALLOW_ANONYMOUS are unusable; the app must not start."""


@dataclass(frozen=True)
class Principal:
    fingerprint: str
    groups: list[str]


def fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:8]


class KeyRing:
    """Every key implicitly includes the open group, so `all` means any authenticated caller.

    Keys are held as sha256 digests and compared against every entry with
    `hmac.compare_digest`, so lookup time does not depend on which key matched or
    how many leading characters agree, and plaintext keys are not kept in memory."""

    def __init__(self, keys: dict[str, list[str]]) -> None:
        self._entries = [
            (
                hashlib.sha256(key.encode()).digest(),
                Principal(fingerprint(key), list(dict.fromkeys([*groups, OPEN_GROUP]))),
            )
            for key, groups in keys.items()
        ]

    def lookup(self, key: str) -> Principal | None:
        digest = hashlib.sha256(key.encode()).digest()
        found = None
        for known, principal in self._entries:
            if hmac.compare_digest(known, digest):
                found = principal
        return found


def build_keyring(settings: Settings) -> KeyRing | None:
    """None means anonymous access, which must be enabled explicitly."""
    raw = settings.api_keys.get_secret_value().strip() if settings.api_keys else ""
    if not raw:
        if not settings.allow_anonymous:
            raise AuthConfigError(
                "API_KEYS is not set; set it or, for local development only, ALLOW_ANONYMOUS=true"
            )
        return None
    return KeyRing(_parse_keys(raw))


def _parse_keys(raw: str) -> dict[str, list[str]]:
    usage = 'API_KEYS must be a JSON object like {"<key>": ["<group>", ...]}'
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise AuthConfigError(f"{usage}: invalid JSON ({e.msg} at position {e.pos})") from None
    if not isinstance(parsed, dict) or not parsed:
        raise AuthConfigError(f"{usage}: expected a non-empty object")
    for key, groups in parsed.items():
        if not key:
            raise AuthConfigError(f"{usage}: keys must not be empty")
        if (
            not isinstance(groups, list)
            or not groups
            or not all(isinstance(g, str) and g for g in groups)
        ):
            raise AuthConfigError(
                f"{usage}: the groups of one key must be a non-empty list of strings"
            )
    return parsed
