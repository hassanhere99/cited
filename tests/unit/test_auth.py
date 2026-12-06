import json

import pytest
from pydantic import SecretStr

from cited.api.auth import AuthConfigError, build_keyring, fingerprint
from cited.config import Settings


def settings(api_keys: str | None, allow_anonymous: bool = False) -> Settings:
    return Settings(
        api_keys=SecretStr(api_keys) if api_keys is not None else None,
        allow_anonymous=allow_anonymous,
    )


def test_keyring_maps_keys_to_groups() -> None:
    keyring = build_keyring(settings(json.dumps({"k-fin": ["all", "finance"], "k-all": ["all"]})))

    assert keyring.lookup("k-fin").groups == ["all", "finance"]
    assert keyring.lookup("k-all").groups == ["all"]
    assert keyring.lookup("k-fin").fingerprint == fingerprint("k-fin")
    assert keyring.lookup("k-fi") is None
    assert keyring.lookup("") is None


def test_every_key_implicitly_includes_all_without_duplicates() -> None:
    keyring = build_keyring(settings('{"a": ["finance"], "b": ["all", "finance"], "c": ["all"]}'))

    assert keyring.lookup("a").groups == ["finance", "all"]
    assert keyring.lookup("b").groups == ["all", "finance"]
    assert keyring.lookup("c").groups == ["all"]


def test_unset_keys_refuse_to_start_unless_anonymous_is_allowed() -> None:
    with pytest.raises(AuthConfigError, match="ALLOW_ANONYMOUS"):
        build_keyring(settings(None))
    with pytest.raises(AuthConfigError, match="ALLOW_ANONYMOUS"):
        build_keyring(settings("  "))

    assert build_keyring(settings(None, allow_anonymous=True)) is None


def test_configured_keys_win_over_allow_anonymous() -> None:
    assert build_keyring(settings('{"k": ["all"]}', allow_anonymous=True)) is not None


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[]",
        "{}",
        '{"k": "all"}',
        '{"k": []}',
        '{"k": ["all", 3]}',
        '{"k": [""]}',
        '{"": ["all"]}',
    ],
)
def test_invalid_keys_are_a_startup_error_that_does_not_echo_them(raw: str) -> None:
    with pytest.raises(AuthConfigError, match="API_KEYS must be a JSON object") as error:
        build_keyring(settings(raw))

    assert raw not in str(error.value)
