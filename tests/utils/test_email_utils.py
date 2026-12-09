import pytest

from upgini.utils.email_utils import EmailSearchKeyConverter


@pytest.mark.parametrize("email", ["o'brien@example.com", "john.doe@example.com"])
def test_email_to_hem_accepts_rfc_atext_characters(email):
    assert EmailSearchKeyConverter._email_to_hem(email) is not None
