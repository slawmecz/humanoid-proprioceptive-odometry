from g1speed import settings


def test_dev_is_the_default_environment(monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)  # raising=False: no error when it is not set anyway
    assert settings.load_settings()["env"] == "dev"


def test_environment_comes_from_the_variable(monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    assert settings.load_settings()["env"] == "test"
