"""Offline tests for HTML/PDF report rendering and report-failure reporting (no network, no fit)."""
import logging
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

import upgini.features_enricher as fe
from upgini.features_enricher import FeaturesEnricher
from upgini.resource_bundle import get_custom_bundle
from upgini.utils import display_utils as du

SEARCH_ID = "11111111-2222-3333-4444-555555555555"


def _features_df() -> pd.DataFrame:
    return pd.DataFrame(
        {"Feature name": ["f_a"], "SHAP": [0.1], "Coverage %": [100.0], "Value preview": ["x"],
         "Provider": ["p"], "Source": ["s"], "Update frequency": ["Daily"]}
    )


def _sources_df() -> pd.DataFrame:
    return pd.DataFrame({"Provider": ["p"], "Source": ["s"]})


def _prepare(features: pd.DataFrame):
    return du.prepare_and_show_report(features, _sources_df(), None, None, SEARCH_ID, "a@b.c", ["PHONE"])


@pytest.fixture
def notebook(monkeypatch):
    """Pretend to run in Jupyter and record everything passed to IPython.display."""
    import IPython.display as ipd

    shown = []
    monkeypatch.setattr(du, "ipython_available", lambda: True)
    monkeypatch.setattr(ipd, "display", lambda *a, **k: shown.append(a[0].data))
    return shown


# ---- display_utils: rendering ----


def test_pdf_button_is_built_from_unicode_source(notebook):
    # regression: xhtml2pdf>=0.2.20 raises TypeError for `encoding=` together with a str source
    html = du.make_html_report(_features_df(), _sources_df(), None, None, None, SEARCH_ID, "a@b.c", ["PHONE"])
    du.show_button_download_pdf(html + "<p>Кириллица</p>")
    assert len(notebook) == 1 and "data:application/pdf;base64,JVBERi" in notebook[0]


def test_prepare_report_shows_pdf_button(notebook):
    _prepare(_features_df())
    assert len(notebook) == 1 and "data:application/pdf;base64,JVBERi" in notebook[0]


def test_open_report_button_is_shown(notebook):
    du.show_button_open_report("<html><body>report</body></html>", download_name="r.html")
    assert len(notebook) == 1 and 'download="r.html"' in notebook[0] and "data:text/html;base64," in notebook[0]


def test_reports_do_nothing_outside_notebook(monkeypatch):
    monkeypatch.setattr(du, "ipython_available", lambda: False)
    assert du.show_button_open_report("<html></html>") is None
    assert _prepare(_features_df()) is None


def test_prepare_report_skips_when_no_features(notebook):
    assert _prepare(pd.DataFrame()) is None
    assert notebook == []


# ---- display_utils: errors are not swallowed ----


def _broken_pisa(monkeypatch):
    from xhtml2pdf import pisa

    monkeypatch.setattr(pisa, "CreatePDF", lambda **kw: SimpleNamespace(err=2))  # writes nothing


def _missing_xhtml2pdf(monkeypatch):
    monkeypatch.setitem(sys.modules, "xhtml2pdf", None)  # `from xhtml2pdf import pisa` -> ImportError


def _broken_tempfile(monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(du, "_base64_from_tempfile", boom)


def _broken_html(monkeypatch):
    def boom(*a, **k):
        raise ValueError("broken html")

    monkeypatch.setattr(du, "make_html_report", boom)


@pytest.mark.parametrize(
    "break_it, call, error",
    [
        (_broken_pisa, lambda: du.show_button_download_pdf("<html></html>"), RuntimeError),
        (_missing_xhtml2pdf, lambda: du.show_button_download_pdf("<html></html>"), ImportError),
        (_broken_tempfile, lambda: du.show_button_open_report("<html></html>"), OSError),
        (_broken_html, lambda: _prepare(_features_df()), ValueError),
    ],
)
def test_render_errors_propagate(monkeypatch, notebook, break_it, call, error):
    break_it(monkeypatch)
    with pytest.raises(error):
        call()
    assert notebook == []


def test_non_fatal_pdf_errors_still_produce_button(monkeypatch, notebook):
    # xhtml2pdf reports `err` for e.g. unsupported CSS but still writes a usable PDF
    from xhtml2pdf import pisa

    def write_pdf_with_error(src, dest, **kw):
        dest.write(b"%PDF-1.4 fake")
        return SimpleNamespace(err=1)

    monkeypatch.setattr(pisa, "CreatePDF", write_pdf_with_error)
    du.show_button_download_pdf("<html></html>")
    assert len(notebook) == 1


# ---- FeaturesEnricher.__show_report_button: failures are logged, shown once, never raised ----


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def enricher(monkeypatch):
    e = object.__new__(FeaturesEnricher)
    e.bundle = get_custom_bundle()
    e._reported_report_failures = set()
    e.logger = logging.getLogger("report_failure_test")
    # other tests create Dataset() without a logger, which sets the ROOT logger to FATAL
    e.logger.setLevel(logging.DEBUG)
    e.capture = _Capture()
    e.logger.handlers = [e.capture]
    e.logger.propagate = False
    e.search_id = SEARCH_ID
    e._search_task = SimpleNamespace(search_task_id=SEARCH_ID)
    e._features_info_without_links = pd.DataFrame()
    e.relevant_data_sources = pd.DataFrame()
    e.metrics = None
    e.get_autofe_features_description = lambda: None
    e.rest_client = SimpleNamespace(get_current_email=lambda: "a@b.c")
    e._search_key_names = lambda: []
    monkeypatch.setattr(FeaturesEnricher, "_has_no_important_features", lambda self: False)
    monkeypatch.setattr(FeaturesEnricher, "_has_single_ensemble_score", lambda self: False)
    monkeypatch.setattr(FeaturesEnricher, "_get_eval_sets_drift_summary", lambda self: None)
    return e


def _show(e):
    return e._FeaturesEnricher__show_report_button()


def _raise_with_cause(**kwargs):
    try:
        raise TypeError("Cannot set an encoding with a unicode input")
    except TypeError as inner:
        raise RuntimeError("pdf build failed") from inner


def _errors(e):
    return [r for r in e.capture.records if r.levelno == logging.ERROR]


def test_pdf_failure_is_logged_with_ids_shown_and_does_not_raise(monkeypatch, enricher, capsys):
    monkeypatch.setattr(fe, "prepare_and_show_report", _raise_with_cause)

    assert _show(enricher) is None  # no exception

    assert "Failed to render PDF report" in capsys.readouterr().out  # visible in the notebook
    (error,) = _errors(enricher)
    assert error.getMessage().startswith(f"Failed to render PDF report: search_id={SEARCH_ID}")
    assert "TypeError: Cannot set an encoding" in error.getMessage()  # root cause
    assert error.exc_info is not None  # stack trace
    for key, value in {"search_id": SEARCH_ID, "search_task_id": SEARCH_ID, "report_type": "PDF",
                       "error_type": "RuntimeError"}.items():
        assert getattr(error, key) == value
    assert hasattr(error, "correlation_id")


def test_failure_is_shown_once_but_logged_every_time(monkeypatch, enricher, capsys):
    monkeypatch.setattr(fe, "prepare_and_show_report", _raise_with_cause)
    _show(enricher)
    _show(enricher)
    assert capsys.readouterr().out.count("Failed to render PDF report") == 1
    assert len(_errors(enricher)) == 2


def test_pdf_failure_without_search_task_uses_search_id(monkeypatch, enricher):
    enricher._search_task = None
    seen = {}
    monkeypatch.setattr(fe, "prepare_and_show_report", lambda **kw: seen.update(kw) or "button")
    assert _show(enricher) == "button"
    assert seen["search_id"] == SEARCH_ID


def test_html_failure_falls_back_to_pdf_silently(monkeypatch, enricher, capsys):
    monkeypatch.setattr(FeaturesEnricher, "_has_single_ensemble_score", lambda self: True)

    def html_boom(self):
        raise ValueError("bad html")

    monkeypatch.setattr(FeaturesEnricher, "_score_report_html", html_boom)
    monkeypatch.setattr(fe, "prepare_and_show_report", lambda **kw: "pdf-button")

    assert _show(enricher) == "pdf-button"  # fallback works
    assert capsys.readouterr().out == ""  # user got a report: nothing to alarm about
    (error,) = _errors(enricher)  # ...but the failure still goes to the logs
    assert error.report_type == "HTML" and "Failed to render HTML report" in error.getMessage()


def test_html_and_pdf_failures_are_both_reported(monkeypatch, enricher, capsys):
    monkeypatch.setattr(FeaturesEnricher, "_has_single_ensemble_score", lambda self: True)

    def html_boom(self):
        raise ValueError("bad html")

    monkeypatch.setattr(FeaturesEnricher, "_score_report_html", html_boom)
    monkeypatch.setattr(fe, "prepare_and_show_report", _raise_with_cause)

    assert _show(enricher) is None
    assert "Failed to render PDF report" in capsys.readouterr().out
    assert [r.report_type for r in _errors(enricher)] == ["HTML", "PDF"]


def test_cyclic_exception_chain_does_not_hang(monkeypatch, enricher):
    a, b = RuntimeError("a"), RuntimeError("b")
    a.__cause__, b.__cause__ = b, a

    def boom(**kwargs):
        raise a

    monkeypatch.setattr(fe, "prepare_and_show_report", boom)
    assert _show(enricher) is None
    assert len(_errors(enricher)) == 1


def test_logging_failure_never_breaks_flow(monkeypatch, enricher):
    monkeypatch.setattr(fe, "prepare_and_show_report", _raise_with_cause)
    enricher.bundle = SimpleNamespace(get=lambda key: 1 / 0)  # broken message bundle
    assert _show(enricher) is None
