import dataclasses
import datetime
import gc
import json
import logging
import os
import sys
import tempfile
import time
import uuid
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from typing import Any, Callable, Dict, Iterable, Optional

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)
from scipy.stats import ks_2samp
from sklearn.base import TransformerMixin
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import BaseCrossValidator, TimeSeriesSplit
from sklearn.preprocessing import OrdinalEncoder

from upgini.autofe.feature import Feature
from upgini.autofe.timeseries import TimeSeriesBase
from upgini.autofe.utils import pydantic_dump_method
from upgini.autofe.vector import EnsembleModel
from upgini.data_source.data_source_publisher import CommercialSchema
from upgini.dataset import Dataset
from upgini.errors import HttpError, ValidationError
from upgini.http import (
    UPGINI_API_KEY,
    LoggerFactory,
    ProgressStage,
    SearchProgress,
    get_rest_client,
)
from upgini.mdc import MDC
from upgini.mdc.context import get_mdc_fields
from upgini.metadata import (
    COUNTRY,
    CURRENT_DATE_COL,
    DEFAULT_INDEX,
    ENTITY_SYSTEM_RECORD_ID,
    EVAL_SET_INDEX,
    ORIGINAL_INDEX,
    RENAMED_INDEX,
    SEARCH_KEY_UNNEST,
    SORT_ID,
    SYSTEM_RECORD_ID,
    TARGET,
    AddInfo,
    AutoFEParameters,
    CVType,
    FeaturesMetadataV2,
    FileColumnMeaningType,
    FileColumnMetadata,
    GeneratedFeatureMetadata,
    ModelTaskType,
    RuntimeParameters,
    SearchKey,
)
from upgini.metrics import (
    EstimatorWrapper,
    define_scorer,
    format_metrics_for_display,
    put_cv_metric,
    validate_scoring_argument,
)
from upgini.normalizer.normalize_utils import Normalizer
from upgini.resource_bundle import ResourceBundle, bundle, get_custom_bundle
from upgini.search_task import SearchTask
from upgini.spinner import Spinner
from upgini.utils import combine_search_keys, find_numbers_with_decimal_comma
from upgini.utils.blocked_time_series import BlockedTimeSeriesSplit
from upgini.utils.country_utils import CountrySearchKeyDetector
from upgini.utils.custom_loss_utils import (
    get_additional_params_custom_loss,
    get_runtime_params_custom_loss,
)
from upgini.utils.cv_utils import CVConfig, get_groups
from upgini.utils.datetime_utils import (
    DateSearchKeyDetector,
    DateTimeConverter,
    is_blocked_time_series,
    is_dates_distribution_valid,
    is_time_series,
)
from upgini.utils.deduplicate_utils import (
    clean_full_duplicates,
    remove_fintech_duplicates,
)
from upgini.report.assemble import (
    _generated_feature_names,
    _parse_generated_feature,
    assemble_report_data,
    autofe_rows_from_description,
    build_search_results,
)
from upgini.report.html import generate_html_report
from upgini.report.stats import make_report_frame
from upgini.utils.display_utils import (
    display_html_dataframe,
    do_without_pandas_limits,
    ipython_available,
    prepare_and_show_report,
    show_button_open_report,
    show_request_quote_button,
)
from upgini.utils.email_utils import (
    EmailDomainGenerator,
    EmailSearchKeyConverter,
    EmailSearchKeyDetector,
)
from upgini.utils.feature_info import FeatureInfo, _round_shap_value
from upgini.utils.features_validator import FeaturesValidator
from upgini.utils.format import Format
from upgini.utils.hash_utils import file_hash, hash_input
from upgini.utils.pyarrow_utils import import_pyarrow_modules
from upgini.utils.ip_utils import IpSearchKeyConverter
from upgini.utils.search_key_derivations import get_derived_search_key_columns
from upgini.utils.phone_utils import PhoneSearchKeyDetector
from upgini.utils.postal_code_utils import PostalCodeSearchKeyDetector
from upgini.utils.psi import calculate_features_psi, calculate_sparsity_psi

try:
    from upgini.utils.progress_bar import CustomProgressBar as ProgressBar
except Exception:
    from upgini.utils.fallback_progress_bar import (
        CustomFallbackProgressBar as ProgressBar,
    )

from upgini.utils.config import SampleConfig
from upgini.utils.sample_utils import SampleColumns, _num_samples, sample
from upgini.utils.sort import sort_columns
from upgini.utils.target_utils import calculate_psi, define_task, is_imbalanced
from upgini.utils.warning_counter import WarningCounter
from upgini.version_validator import validate_version

DEMO_DATASET_HASHES = [
    "7c354d1b1794c53ac7d7e5a2f2574568b660ca9159bc0d2aca9c7127ebcea2f7",  # demo_salary fit
    "2519c9077c559f8975fdcdb5c50e9daae8d50b1d8a3ec72296c65ea7276f8812",  # demo_salary transform
]

MATCH_HASH = "_match_hash"


class FeaturesEnricher(TransformerMixin):
    """Retrieve external features via Upgini that are most relevant to predict your target.

    Parameters
    ----------
    search_keys: dict of str->SearchKey or int->SearchKey
        dictionary with column names or indices mapping to key types.
        Each of this columns will be used as a search key to find features.

    country_code: str, optional (default=None)
        If defined, set this ISO-3166 country code for all rows in the dataset.

    model_task_type: ModelTaskType, optional (default=None)
        Type of training model. If not specified, the type will be autodetected.

    api_key: str, optional (default=None)
        Token to authorize search requests. You can get it on https://profile.upgini.com/.
        If not specified, the value will be read from the environment variable UPGINI_API_KEY.

    endpoint: str, optional (default=None)
        URL of Upgini API where search requests are submitted.
        If not specified, use the default value. Don't overwrite it if you are unsure.

    search_id: str, optional (default=None)
        Identifier of a previously fitted enricher to continue using it without refitting.
        If not specified, you must fit the enricher before calling transform.

    date_format: str, optional (default=None)
        Format of dates if they are represented by strings. For example: %Y-%m-%d.

    cv: CVType, optional (default=None)
        Type of cross validation: CVType.k_fold, CVType.time_series, CVType.blocked_time_series.
        Default cross validation is k-fold for regressions and stratified k-fold for classifications.

    loss: str, optional (default=None)
        Custom loss function to use for feature selection and metrics calculation.

    shared_datasets: list of str, optional (default=None)
        list of private shared dataset ids for custom search
    """

    TARGET_NAME = "target"
    RANDOM_STATE = 42
    # Search keys that are also model features (kept in feature_names_ / metrics).
    # Phone, date, IP, email are join keys only.
    _FEATURE_SEARCH_KEY_TYPES = frozenset({SearchKey.COUNTRY, SearchKey.POSTAL_CODE})
    CALCULATE_METRICS_THRESHOLD = 50_000_000
    CALCULATE_METRICS_MIN_THRESHOLD = 500
    GENERATE_FEATURES_LIMIT = 10
    EMPTY_FEATURES_INFO = pd.DataFrame(
        columns=[
            bundle.get("features_info_name"),
            bundle.get("features_info_shap"),
            bundle.get("features_info_hitrate"),
            bundle.get("features_info_value_preview"),
            bundle.get("features_info_provider"),
            bundle.get("features_info_source"),
            # bundle.get("features_info_commercial_schema"),
            bundle.get("features_info_update_frequency"),
        ]
    )
    EMPTY_INTERNAL_FEATURES_INFO = pd.DataFrame(
        columns=[
            bundle.get("features_info_name"),
            bundle.get("features_info_shap"),
            bundle.get("features_info_hitrate"),
            bundle.get("features_info_value_preview"),
            bundle.get("features_info_provider"),
            bundle.get("features_info_source"),
            bundle.get("features_info_commercial_schema"),
            bundle.get("features_info_update_frequency"),
        ]
    )
    EMPTY_DATA_SOURCES = pd.DataFrame(
        columns=[
            bundle.get("features_info_provider"),
            bundle.get("features_info_source"),
            bundle.get("relevant_data_sources_all_shap"),
            bundle.get("relevant_data_sources_number"),
        ]
    )

    def __init__(
        self,
        search_keys: dict[str, SearchKey] | None = None,
        country_code: str | None = None,
        model_task_type: ModelTaskType | str | None = None,
        api_key: str | None = None,
        endpoint: str | None = None,
        search_id: str | None = None,
        shared_datasets: list[str] | None = None,
        runtime_parameters: RuntimeParameters | None = None,
        date_format: str | None = None,
        random_state: int = 42,
        cv: CVType | None = None,
        loss: str | None = None,
        autodetect_search_keys: bool = True,
        # deprecated, use text_features instead
        generate_features: list[str] | None = None,
        text_features: list[str] | None = None,
        columns_for_online_api: list[str] | None = None,
        round_embeddings: int | None = None,
        logs_enabled: bool = True,
        raise_validation_error: bool = True,
        exclude_columns: list[str] | None = None,
        baseline_score_column: Any | None = None,
        client_ip: str | None = None,
        client_visitorid: str | None = None,
        custom_bundle_config: str | None = None,
        add_date_if_missing: bool = False,
        disable_force_downsampling: bool = False,
        id_columns: list[str] | None = None,
        generate_search_key_features: bool = True,
        sample_config: SampleConfig | None = None,
        print_trace_id: bool = False,
        print_loaded_report: bool = True,
        **kwargs,
    ):
        self.bundle = get_custom_bundle(custom_bundle_config)
        self._api_key = api_key or os.environ.get(UPGINI_API_KEY)
        if self._api_key is not None and not isinstance(self._api_key, str):
            raise ValidationError(f"api_key should be `string`, but passed: `{api_key}`")
        self.rest_client = get_rest_client(endpoint, self._api_key, client_ip, client_visitorid)
        self.client_ip = client_ip
        self.client_visitorid = client_visitorid

        self.logs_enabled = logs_enabled
        if logs_enabled:
            self.logger = LoggerFactory().get_logger(endpoint, self._api_key, client_ip, client_visitorid)
        else:
            self.logger = logging.getLogger("muted_logger")
            self.logger.setLevel("FATAL")

        if len(kwargs) > 0:
            msg = f"WARNING: Unsupported arguments: {kwargs}"
            self.logger.warning(msg)
            print(msg)

        self.passed_features: list[str] = []
        self.df_with_original_index: pd.DataFrame | None = None
        self._fit_match_search_keys: dict[str, SearchKey] | None = None
        self.fit_columns_renaming: dict[str, str] | None = None
        self.country_added = False
        self.fit_generated_features: list[str] = []
        self.fit_dropped_features: set[str] = set()
        self.fit_search_keys = search_keys
        self.warning_counter = WarningCounter()
        self._reported_report_failures: set[str] = set()
        self.X: pd.DataFrame | None = None
        self.y: pd.Series | None = None
        self.eval_set: list[tuple] | None = None
        self.autodetected_search_keys: dict[str, SearchKey] | None = None
        self.imbalanced = False
        self.fit_select_features = True
        self.__cached_sampled_datasets: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict, dict, dict]] = (
            dict()
        )

        validate_version(self.logger)

        self.search_keys = search_keys or {}
        self.id_columns = id_columns
        self.id_columns_encoder = None
        self.country_code = country_code
        self.__validate_search_keys(self.search_keys, search_id)

        self.model_task_type = ModelTaskType.parse(model_task_type)
        self.endpoint = endpoint
        self._search_task: SearchTask | None = None
        self.features_info: pd.DataFrame = self.EMPTY_FEATURES_INFO
        self._features_info_without_links: pd.DataFrame = self.EMPTY_FEATURES_INFO
        self._internal_features_info: pd.DataFrame = self.EMPTY_INTERNAL_FEATURES_INFO
        self.relevant_data_sources: pd.DataFrame = self.EMPTY_DATA_SOURCES
        self._relevant_data_sources_wo_links: pd.DataFrame = self.EMPTY_DATA_SOURCES
        self.metrics: pd.DataFrame | None = None
        self.metrics_raw: pd.DataFrame | None = None
        self.metrics_metric_name: str | None = None
        self.feature_names_ = []
        self.external_source_feature_names = []
        self.feature_importances_ = []
        self.psi_values: dict[str, float | None] | None = None
        self.unstable_features: set[str] = set()
        self.search_id = search_id
        self.disable_force_downsampling = disable_force_downsampling
        self.print_trace_id = print_trace_id
        self.add_info: AddInfo | None = None
        self.search_duration_seconds: float | None = None
        self.report_html: str | None = None
        self.baseline_score_column = baseline_score_column

        if search_id:
            search_task = SearchTask(search_id, rest_client=self.rest_client, logger=self.logger)

            print(self.bundle.get("search_by_task_id_start"))
            trace_id = self._get_trace_id()
            with MDC(correlation_id=trace_id, search_task_id=search_id):
                try:
                    self.logger.debug(f"FeaturesEnricher created from existing search: {search_id}")
                    self._search_task = search_task.poll_result(trace_id, quiet=True, check_fit=True)
                    file_metadata = self._search_task.get_file_metadata(trace_id)
                    self.add_info = self._search_task.get_add_info(trace_id)
                    x_columns = [c.name for c in file_metadata.columns]
                    # self.fit_columns_renaming = {c.name: c.originalName for c in file_metadata.columns}
                    self.fit_columns_renaming = (
                        self.add_info.columns_renaming
                        if self.add_info is not None and self.add_info.columns_renaming is not None
                        else {c.name: c.originalName for c in file_metadata.columns}
                    )
                    df = pd.DataFrame(columns=x_columns)
                    self.__prepare_feature_importances(df, silent=True, update_selected_features=False)
                    if print_loaded_report:
                        self.__show_selected_features()
                        self.__show_report_button()
                    # TODO validate search_keys with search_keys from file_metadata
                    print(self.bundle.get("search_by_task_id_finish"))
                    self.logger.debug(f"Successfully initialized with search_id: {search_id}")
                except HttpError as e:
                    if "Interrupted by client" in e.args[0]:
                        raise ValidationError("Search was cancelled")
                except Exception as e:
                    print(self.bundle.get("failed_search_by_task_id"))
                    self.logger.exception(f"Failed to find search_id: {search_id}")
                    raise e

        self.runtime_parameters = runtime_parameters or RuntimeParameters()
        self.runtime_parameters.properties["feature_generation_params.hash_index"] = True
        if "UPGINI_RUNTIME_PARAMETERS" in os.environ:
            external_params = os.getenv("UPGINI_RUNTIME_PARAMETERS")
            if external_params:
                try:
                    external_params_dict = json.loads(external_params)
                    self.runtime_parameters.properties.update(external_params_dict)
                    self.logger.info(f"Added external runtime parameters: {external_params_dict}")
                except json.JSONDecodeError:
                    self.logger.error(f"Failed to parse external runtime parameters: {external_params}")
                    print(f"Failed to parse external runtime parameters: {external_params}")
        self.date_format = date_format
        self.random_state = random_state
        self.autodetect_search_keys = autodetect_search_keys
        self.cv = cv
        if cv is not None:
            self.runtime_parameters.properties["cv_type"] = cv.name
        self.loss = loss.lower() if loss is not None else None

        self.shared_datasets = shared_datasets
        if shared_datasets is not None:
            self.runtime_parameters.properties["shared_datasets"] = ",".join(shared_datasets)
        self.generate_features = text_features or generate_features
        self.round_embeddings = round_embeddings
        if self.generate_features is not None:
            if len(self.generate_features) > self.GENERATE_FEATURES_LIMIT:
                msg = self.bundle.get("too_many_generate_features").format(self.GENERATE_FEATURES_LIMIT)
                self.logger.error(msg)
                raise ValidationError(msg)
            self.runtime_parameters.properties["generate_features"] = ",".join(self.generate_features)
            if round_embeddings is not None:
                if not isinstance(round_embeddings, int) or round_embeddings < 0:
                    msg = self.bundle.get("invalid_round_embeddings")
                    self.logger.error(msg)
                    raise ValidationError(msg)
                self.runtime_parameters.properties["round_embeddings"] = round_embeddings
        self.columns_for_online_api = columns_for_online_api
        if columns_for_online_api is not None:
            self.runtime_parameters.properties["columns_for_online_api"] = ",".join(columns_for_online_api)

        self.sample_config = self._get_sample_config(sample_config)

        self.raise_validation_error = raise_validation_error
        self.exclude_columns = exclude_columns
        self.add_date_if_missing = add_date_if_missing
        self.generate_search_key_features = generate_search_key_features

        self.features_info_display_handle = None
        self.data_sources_display_handle = None
        self.autofe_features_display_handle = None
        self.report_button_handle = None

    def _get_sample_config(self, sample_config: SampleConfig | None = None):
        sample_config = sample_config or SampleConfig(force_sample_size=Dataset.FORCE_SAMPLE_SIZE)

        maybe_downsampling_limit = self.runtime_parameters.properties.get("downsampling_limit")
        if maybe_downsampling_limit is not None:
            sample_config.fit_sample_rows = int(maybe_downsampling_limit)
            sample_config.fit_sample_threshold = int(maybe_downsampling_limit)

        return sample_config

    def _get_api_key(self):
        return self._api_key

    def _set_api_key(self, api_key: str):
        self._api_key = api_key
        if self.logs_enabled:
            self.logger = LoggerFactory().get_logger(
                self.endpoint, self._api_key, self.client_ip, self.client_visitorid
            )

    api_key = property(_get_api_key, _set_api_key)

    def _get_or_create_oot_target(self, eval_x: pd.DataFrame) -> pd.Series:
        for stored_x, stored_y in self.eval_set or []:
            if eval_x is stored_x:
                return stored_y
        return pd.Series(np.nan, index=eval_x.index)

    def _check_eval_set(self, eval_set, X):
        checked_eval_set = []
        if eval_set is None:
            return checked_eval_set
        if isinstance(eval_set, tuple):
            eval_set = [eval_set]
        if not isinstance(eval_set, list):
            raise ValidationError(self.bundle.get("unsupported_type_eval_set").format(type(eval_set)))
        for i, eval_pair in enumerate(eval_set or [], 1):
            # Handle OOT
            if isinstance(eval_pair, pd.DataFrame):
                eval_pair = (eval_pair, self._get_or_create_oot_target(eval_pair))
            elif isinstance(eval_pair, tuple) and len(eval_pair) == 1:
                eval_pair = (eval_pair[0], self._get_or_create_oot_target(eval_pair[0]))

            if not isinstance(eval_pair, tuple) or len(eval_pair) != 2:
                raise ValidationError(self.bundle.get("eval_set_invalid_tuple_size").format(len(eval_pair)))
            if eval_pair[1] is None:
                eval_pair = (eval_pair[0], self._get_or_create_oot_target(eval_pair[0]))

            if not is_frames_equal(X, eval_pair[0], self.bundle):
                checked_eval_set.append(eval_pair)
            else:
                msg = f"Eval set {i} is equal to train set and will be ignored"
                self.logger.warning(msg)
                print(msg)
        return checked_eval_set

    def fit(
        self,
        X: pd.DataFrame | pd.Series | np.ndarray,
        y: pd.Series | np.ndarray | list,
        eval_set: list[tuple] | tuple | None = None,
        *args,
        exclude_features_sources: list[str] | None = None,
        exclude_features: list[str] | None = None,
        calculate_metrics: bool | None = None,
        estimator: Any | None = None,
        scoring: Callable | str | None = None,
        remove_outliers_calc_metrics: bool | None = None,
        progress_callback: Callable[[SearchProgress], Any] | None = None,
        search_id_callback: Callable[[str], Any] | None = None,
        select_features: bool = True,
        auto_fe_parameters: AutoFEParameters | None = None,
        stability_threshold: float = 0.2,
        stability_agg_func: str = "max",
        **kwargs,
    ):
        """Fit to data.

        Fits transformer to `X` and `y`.

        Parameters
        ----------
        X: pandas.DataFrame of shape (n_samples, n_features)
            Input samples.

        y: array-like of shape (n_samples,)
            Target values.

        eval_set: list[tuple], optional (default=None)
            list of pairs (X, y) for validation.

        exclude_features_sources: list of str, optional (default=None)
            Feature names whose data sources should be excluded.

        exclude_features: list of str, optional (default=None)
            Feature names to exclude. Can be combined with exclude_features_sources.

        calculate_metrics: bool, optional (default=None)
            Whether to calculate and show metrics.

        estimator: sklearn-compatible estimator, optional (default=None)
            Custom estimator for metrics calculation.

        scoring: string or callable, optional (default=None)
            A string or a scorer callable object / function with signature scorer(estimator, X, y).
            If None, the estimator's score method is used.

        remove_outliers_calc_metrics, optional (default=True)
            If True then rows with target ouliers will be dropped on metrics calculation

        select_features: bool, optional (default=False)
            If True, return only selected features both from input and data sources.
            Otherwise, return all features from input and only selected features from data sources.
            Important client features are always shown in the features report.

        stability_threshold: float, optional (default=0.2)
            PSI threshold for feature stability. Features with PSI above this threshold are dropped from
            the report, except original client features when select_features=False.

        stability_agg_func: str, optional (default="max")
            Function to aggregate stability values. Can be "max", "min", "mean".
        """
        self._ensure_pyarrow_available()
        trace_id = self._get_trace_id()
        if self.print_trace_id:
            print(f"https://app.datadoghq.eu/logs?query=%40correlation_id%3A{trace_id}")
        start_time = time.time()
        auto_fe_parameters = AutoFEParameters() if auto_fe_parameters is None else auto_fe_parameters
        search_progress = SearchProgress(0.0, ProgressStage.START_FIT)
        if progress_callback is not None:
            progress_callback(search_progress)
            progress_bar = None
        else:
            progress_bar = ProgressBar()
            progress_bar.progress = search_progress.to_progress_bar()
            progress_bar.display()

        with MDC(correlation_id=trace_id):
            if len(args) > 0:
                msg = f"WARNING: Unsupported positional arguments for fit: {args}"
                self.logger.warning(msg)
                print(msg)
            if len(kwargs) > 0:
                msg = f"WARNING: Unsupported named arguments for fit: {kwargs}"
                self.logger.warning(msg)
                print(msg)

            self.logger.info("Start fit")

            self.__validate_search_keys(self.search_keys)

            # Validate client estimator params
            self._get_and_validate_client_cat_features(estimator, X, self.search_keys)

            try:
                self.X = X
                self.y = y
                self.eval_set = self._check_eval_set(eval_set, X)
                self.dump_input(X, y, self.eval_set)
                self.__set_select_features(select_features)
                self.__inner_fit(
                    X,
                    y,
                    self.eval_set,
                    progress_bar,
                    start_time=start_time,
                    exclude_features_sources=exclude_features_sources,
                    exclude_features=exclude_features,
                    calculate_metrics=calculate_metrics,
                    estimator=estimator,
                    scoring=scoring,
                    stability_threshold=stability_threshold,
                    stability_agg_func=stability_agg_func,
                    remove_outliers_calc_metrics=remove_outliers_calc_metrics,
                    auto_fe_parameters=auto_fe_parameters,
                    progress_callback=progress_callback,
                    search_id_callback=search_id_callback,
                )
                self.logger.info("Fit finished successfully")
                search_progress = SearchProgress(100.0, ProgressStage.FINISHED)
                if progress_bar is not None:
                    progress_bar.progress = search_progress.to_progress_bar()
                if progress_callback is not None:
                    progress_callback(search_progress)
            except Exception as e:
                search_progress = SearchProgress(100.0, ProgressStage.FAILED)
                if progress_bar is not None:
                    progress_bar.progress = search_progress.to_progress_bar()
                if progress_callback is not None:
                    progress_callback(search_progress)
                error_message = "Failed on inner fit" + (
                    " with validation error" if isinstance(e, ValidationError) else ""
                )
                self.logger.exception(error_message)
                if len(e.args) > 0 and (
                    "File doesn't intersect with any ADS" in str(e.args[0]) or "Empty intersection" in str(e.args[0])
                ):
                    self.__display_support_link(self.bundle.get("features_info_zero_important_features"))
                elif isinstance(e, ValidationError):
                    self._dump_python_libs()
                    self._show_error(str(e))
                    if self.raise_validation_error:
                        raise e
                else:
                    self._dump_python_libs()
                    self.__display_support_link()
                    raise e
            finally:
                self.logger.info(f"Fit elapsed time: {time.time() - start_time}")

    def __set_select_features(self, select_features: bool):
        self.fit_select_features = select_features
        self.runtime_parameters.properties["select_features"] = select_features

    def fit_transform(
        self,
        X: pd.DataFrame | pd.Series | np.ndarray,
        y: pd.DataFrame | pd.Series | np.ndarray | list,
        eval_set: list[tuple] | tuple | None = None,
        *args,
        exclude_features_sources: list[str] | None = None,
        exclude_features: list[str] | None = None,
        keep_input: bool = True,
        calculate_metrics: bool | None = None,
        scoring: Callable | str | None = None,
        estimator: Any | None = None,
        remove_outliers_calc_metrics: bool | None = None,
        progress_callback: Callable[[SearchProgress], Any] | None = None,
        select_features: bool = True,
        auto_fe_parameters: AutoFEParameters | None = None,
        stability_threshold: float = 0.2,
        stability_agg_func: str = "max",
        **kwargs,
    ) -> pd.DataFrame:
        """Fit to data, then transform it.

        Fits transformer to `X` and `y` and returns a transformed version of `X`.

        Parameters
        ----------
        X: pandas.DataFrame of shape (n_samples, n_features)
            Input samples.

        y: array-like of shape (n_samples,)
            Target values.

        eval_set: list[tuple], optional (default=None)
            list of pairs (X, y) for validation.

        exclude_features_sources: list of str, optional (default=None)
            Feature names whose data sources should be excluded.

        exclude_features: list of str, optional (default=None)
            Feature names to exclude. Can be combined with exclude_features_sources.

        keep_input: bool, optional (default=True)
            keep_input: bool, optional (default=True)
            If True, then all search keys, ID columns, selected client features and enriched columns will be returned.
            If False, then only enriched columns are returned.

        estimator: sklearn-compatible estimator, optional (default=None)
            Custom estimator for metrics calculation.

        scoring: string or callable, optional (default=None)
            A string or a scorer callable object / function with signature scorer(estimator, X, y).
            If None, the estimator's score method is used.

        remove_outliers_calc_metrics, optional (default=True)
            If True then rows with target ouliers will be dropped on metrics calculation

        select_features: bool, optional (default=False)
            If True, return only selected features both from input and data sources.
            Otherwise, return all features from input and only selected features from data sources.
            Important client features are always shown in the features report.

        stability_threshold: float, optional (default=0.2)
            PSI threshold for feature stability. Features with PSI above this threshold are dropped from
            the report, except original client features when select_features=False.

        stability_agg_func: str, optional (default="max")
            Function to aggregate stability values. Can be "max", "min", "mean".

        Returns
        -------
        X_new: pandas.DataFrame of shape (n_samples, n_features_new)
            Transformed dataframe, enriched with valuable features.
        """

        self.warning_counter.reset()
        auto_fe_parameters = AutoFEParameters() if auto_fe_parameters is None else auto_fe_parameters
        trace_id = self._get_trace_id()
        if self.print_trace_id:
            print(f"https://app.datadoghq.eu/logs?query=%40correlation_id%3A{trace_id}")
        start_time = time.time()
        with MDC(correlation_id=trace_id):
            if len(args) > 0:
                msg = f"WARNING: Unsupported positional arguments for fit_transform: {args}"
                self.logger.warning(msg)
                print(msg)
            if len(kwargs) > 0:
                msg = f"WARNING: Unsupported named arguments for fit_transform: {kwargs}"
                self.logger.warning(msg)
                print(msg)

            self.logger.info("Start fit_transform")

            self.__validate_search_keys(self.search_keys)

            search_progress = SearchProgress(0.0, ProgressStage.START_FIT)
            if progress_callback is not None:
                progress_callback(search_progress)
                progress_bar = None
            else:
                progress_bar = ProgressBar()
                progress_bar.progress = search_progress.to_progress_bar()
                progress_bar.display()
            try:
                self.X = X
                self.y = y
                self.eval_set = self._check_eval_set(eval_set, X)
                self.__set_select_features(select_features)
                self.dump_input(X, y, self.eval_set)

                self.__inner_fit(
                    X,
                    y,
                    self.eval_set,
                    progress_bar,
                    start_time=start_time,
                    exclude_features_sources=exclude_features_sources,
                    exclude_features=exclude_features,
                    calculate_metrics=calculate_metrics,
                    scoring=scoring,
                    estimator=estimator,
                    stability_threshold=stability_threshold,
                    stability_agg_func=stability_agg_func,
                    remove_outliers_calc_metrics=remove_outliers_calc_metrics,
                    auto_fe_parameters=auto_fe_parameters,
                    progress_callback=progress_callback,
                )
                self.logger.info("Inner fit finished successfully")
                search_progress = SearchProgress(100.0, ProgressStage.FINISHED)
                if progress_bar is not None:
                    progress_bar.progress = search_progress.to_progress_bar()
                if progress_callback is not None:
                    progress_callback(search_progress)
            except Exception as e:
                search_progress = SearchProgress(100.0, ProgressStage.FAILED)
                if progress_bar is not None:
                    progress_bar.progress = search_progress.to_progress_bar()
                if progress_callback is not None:
                    progress_callback(search_progress)
                error_message = "Failed on inner fit" + (
                    " with validation error" if isinstance(e, ValidationError) else ""
                )
                self.logger.exception(error_message)
                if len(e.args) > 0 and (
                    "File doesn't intersect with any ADS" in str(e.args[0]) or "Empty intersection" in str(e.args[0])
                ):
                    self.__display_support_link(self.bundle.get("features_info_zero_important_features"))
                    return None
                elif isinstance(e, ValidationError):
                    self._dump_python_libs()
                    self._show_error(str(e))
                    if self.raise_validation_error:
                        raise e
                    return None
                else:
                    self._dump_python_libs()
                    self.__display_support_link()
                    raise e
            finally:
                self.logger.info(f"Fit elapsed time: {time.time() - start_time}")

            result = self.transform(
                X,
                y,
                exclude_features_sources=exclude_features_sources,
                exclude_features=exclude_features,
                keep_input=keep_input,
                silent_mode=True,
                progress_bar=progress_bar,
                progress_callback=progress_callback,
            )
            self.logger.info("Fit_transform finished successfully")
            return result

    def transform(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
        *args,
        exclude_features_sources: list[str] | None = None,
        exclude_features: list[str] | None = None,
        keep_input: bool = True,
        silent_mode=False,
        progress_bar: ProgressBar | None = None,
        progress_callback: Callable[[SearchProgress], Any] | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Transform `X`.

        Returns a transformed version of `X`.

        Parameters
        ----------
        X: pandas.DataFrame of shape (n_samples, n_features)
            Input samples.

        exclude_features_sources: list of str, optional (default=None)
            Feature names whose data sources should be excluded.

        exclude_features: list of str, optional (default=None)
            Feature names to exclude. Can be combined with exclude_features_sources.

        keep_input: bool, optional (default=True)
            keep_input: bool, optional (default=True)
            If True, then all search keys, ID columns, selected client features, enriched columns and intput columns
            that were not present on fit will be returned.
            If False, then only enriched columns are returned.

        Returns
        -------
        X_new: pandas.DataFrame of shape (n_samples, n_features_new)
            Transformed dataframe, enriched with valuable features.
        """
        self._ensure_pyarrow_available()
        self.warning_counter.reset()
        search_progress = SearchProgress(0.0, ProgressStage.START_TRANSFORM)
        if progress_callback is not None:
            progress_callback(search_progress)
            progress_bar = None
        else:
            new_progress = progress_bar is None
            progress_bar = progress_bar or ProgressBar()
            progress_bar.progress = search_progress.to_progress_bar()
            if new_progress:
                progress_bar.display()
        trace_id = self._get_trace_id()
        if self.print_trace_id:
            print(f"https://app.datadoghq.eu/logs?query=%40correlation_id%3A{trace_id}")
        search_id = self.search_id or (self._search_task.search_task_id if self._search_task is not None else None)
        with MDC(correlation_id=trace_id, search_id=search_id):
            self.dump_input(X)
            if len(args) > 0:
                msg = f"WARNING: Unsupported positional arguments for transform: {args}"
                self.logger.warning(msg)
                print(msg)
            if len(kwargs) > 0:
                msg = f"WARNING: Unsupported named arguments for transform: {kwargs}"
                self.logger.warning(msg)
                print(msg)

            start_time = time.time()
            try:
                result, _, _, _ = self.__inner_transform(
                    X,
                    y=y,
                    exclude_features_sources=exclude_features_sources,
                    exclude_features=exclude_features,
                    silent_mode=silent_mode,
                    progress_bar=progress_bar,
                    keep_input=keep_input,
                )
                if result is not None and TARGET in result.columns:
                    result = result.drop(columns=TARGET)
                self.logger.info("Transform finished successfully")
                search_progress = SearchProgress(100.0, ProgressStage.FINISHED)
                if progress_bar is not None:
                    progress_bar.progress = search_progress.to_progress_bar()
                if progress_callback is not None:
                    progress_callback(search_progress)
            except Exception as e:
                search_progress = SearchProgress(100.0, ProgressStage.FINISHED)
                if progress_bar is not None:
                    progress_bar.progress = search_progress.to_progress_bar()
                if progress_callback is not None:
                    progress_callback(search_progress)
                error_message = "Failed on inner transform" + (
                    " with validation error" if isinstance(e, ValidationError) else ""
                )
                self.logger.exception(error_message)
                if len(e.args) > 0 and (
                    "File doesn't intersect with any ADS" in str(e.args[0]) or "Empty intersection" in str(e.args[0])
                ):
                    self.__display_support_link(self.bundle.get("features_info_zero_important_features"))
                    return None
                elif len(e.args) > 0 and (
                    "You have reached the quota limit of trial data usage" in str(e.args[0])
                    or "Current user hasn't access to trial features" in str(e.args[0])
                ):
                    self.__display_support_link(self.bundle.get("trial_quota_limit_riched"))
                    return None
                elif isinstance(e, ValidationError):
                    self._dump_python_libs()
                    self._show_error(str(e))
                    if self.raise_validation_error:
                        raise e
                    return None
                else:
                    if not silent_mode:
                        self._dump_python_libs()
                        self.__display_support_link()
                    raise e
            finally:
                self.logger.info(f"Transform elapsed time: {time.time() - start_time}")

            return result

    def calculate_metrics(
        self,
        X: pd.DataFrame | pd.Series | np.ndarray | None = None,
        y: pd.DataFrame | pd.Series | np.ndarray | list | None = None,
        eval_set: list[tuple] | tuple | None = None,
        *args,
        scoring: Callable | str | None = None,
        cv: BaseCrossValidator | CVType | str | None = None,
        estimator=None,
        exclude_features_sources: list[str] | None = None,
        exclude_features: list[str] | None = None,
        remove_outliers_calc_metrics: bool | None = None,
        internal_call: bool = False,
        progress_bar: ProgressBar | None = None,
        progress_callback: Callable[[SearchProgress], Any] | None = None,
        **kwargs,
    ) -> pd.DataFrame | None:
        """Calculate metrics

        Parameters
        ----------
        X: pandas.DataFrame of shape (n_samples, n_features), optional (default=None)
            Input samples. If not passed then X from fit will be used

        y: array-like of shape (n_samples,), optional (default=None)
            Target values. If X not passed then y from fit will be used

        eval_set: list[tuple], optional (default=None)
            list of pairs (X, y) for validation. If X not passed then eval_set from fit will be used

        scoring: string or callable, optional (default=None)
            A string or a scorer callable object / function with signature scorer(estimator, X, y).
            If None, the estimator's score method is used.

        cv: sklearn.model_selection.BaseCrossValidator, optional (default=None)
            Custom cross validator to calculate metric on train.

        estimator: sklearn-compatible estimator, optional (default=None)
            Custom estimator for metrics calculation. If not passed then CatBoost will be used.

        exclude_features_sources: list of str, optional (default=None)
            Feature names whose data sources should be excluded.

        exclude_features: list of str, optional (default=None)
            Feature names to exclude. Can be combined with exclude_features_sources.

        remove_outliers_calc_metrics, optional (default=True)
            If True then rows with target ouliers will be dropped on metrics calculation

        Returns
        -------
        metrics: pandas.DataFrame
            Dataframe with metrics calculated on train and validation datasets.
        """

        self._ensure_pyarrow_available()
        trace_id = self._get_trace_id()
        start_time = time.time()
        search_id = self.search_id or (self._search_task.search_task_id if self._search_task is not None else None)
        with MDC(correlation_id=trace_id, search_id=search_id):
            self.logger.info("Start calculate metrics")
            if len(args) > 0:
                msg = f"WARNING: Unsupported positional arguments for calculate_metrics: {args}"
                self.logger.warning(msg)
                print(msg)
            if len(kwargs) > 0:
                msg = f"WARNING: Unsupported named arguments for calculate_metrics: {kwargs}"
                self.logger.warning(msg)
                print(msg)

            if X is not None and y is None:
                raise ValidationError("X passed without y")

            self.__validate_search_keys(self.search_keys, self.search_id)
            effective_X = X if X is not None else self.X
            effective_y = y if y is not None else self.y
            effective_eval_set = eval_set if eval_set is not None else self.eval_set
            effective_eval_set = self._check_eval_set(effective_eval_set, effective_X)

            if (
                self._search_task is None
                or self._search_task.provider_metadata_v2 is None
                or len(self._search_task.provider_metadata_v2) == 0
                or effective_X is None
                or effective_y is None
            ):
                raise ValidationError(self.bundle.get("metrics_unfitted_enricher"))

            validated_X, validated_y, validated_eval_set = self._validate_train_eval(
                effective_X, effective_y, effective_eval_set
            )

            if self.X is None:
                self.X = X
                self.id_columns_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(
                    X[self.id_columns or []]
                )
            if self.y is None:
                self.y = y
            if self.eval_set is None:
                self.eval_set = effective_eval_set

            try:
                self.__log_debug_information(
                    validated_X,
                    validated_y,
                    validated_eval_set,
                    exclude_features_sources=exclude_features_sources,
                    exclude_features=exclude_features,
                    cv=cv if cv is not None else self.cv,
                    scoring=scoring,
                    estimator=estimator,
                    remove_outliers_calc_metrics=remove_outliers_calc_metrics,
                )

                validate_scoring_argument(scoring)

                self._validate_baseline_score(validated_X, validated_eval_set)

                if self._has_no_important_features():
                    self.__log_warning(self.bundle.get("metrics_no_important_features"))
                    return None

                if self._has_paid_features(exclude_features_sources, exclude_features):
                    msg = self.bundle.get("metrics_with_paid_features")
                    self.logger.warning(msg)
                    self.__display_support_link(msg)
                    return None

                search_keys = self._get_fit_search_keys_with_original_names()

                cat_features_from_backend = self.__get_categorical_features()
                # Convert to original names
                cat_features_from_backend = [self.fit_columns_renaming.get(c, c) for c in cat_features_from_backend]
                client_cat_features, search_keys_for_metrics = self._get_and_validate_client_cat_features(
                    estimator, validated_X, search_keys
                )
                # Exclude id columns from cat_features
                if self.id_columns and self.id_columns_encoder is not None:
                    if cat_features_from_backend:
                        cat_features_from_backend = [
                            c for c in cat_features_from_backend if c not in self.id_columns_encoder.feature_names_in_
                        ]
                    if client_cat_features:
                        client_cat_features = [
                            c for c in client_cat_features if c not in self.id_columns_encoder.feature_names_in_
                        ]
                for cat_feature in cat_features_from_backend:
                    if cat_feature in search_keys and search_keys[cat_feature] not in self._FEATURE_SEARCH_KEY_TYPES:
                        self.logger.warning(self.bundle.get("cat_feature_search_key").format(cat_feature))
                search_keys_for_metrics = self._collect_search_keys_for_metrics(
                    search_keys, validated_X, search_keys_for_metrics
                )
                self.logger.info(f"Search keys for metrics: {search_keys_for_metrics}")

                prepared_data = self._get_cached_enriched_data(
                    X=X,
                    y=y,
                    eval_set=eval_set,
                    exclude_features_sources=exclude_features_sources,
                    exclude_features=exclude_features,
                    remove_outliers_calc_metrics=remove_outliers_calc_metrics,
                    cv_override=cv,
                    search_keys_for_metrics=search_keys_for_metrics,
                    progress_bar=progress_bar,
                    progress_callback=progress_callback,
                    client_cat_features=client_cat_features,
                    exclude_oot=True,
                )
                if prepared_data is None:
                    return None
                (
                    validated_X,
                    fitting_X,
                    y_sorted,
                    fitting_enriched_X,
                    enriched_y_sorted,
                    fitting_eval_set_dict,
                    search_keys,
                    groups,
                    _cv,
                    columns_renaming,
                    _,
                    _,
                ) = prepared_data

                gc.collect()

                if fitting_X.shape[1] == 0 and fitting_enriched_X.shape[1] == 0:
                    self.__log_warning(self.bundle.get("metrics_no_important_free_features"))
                    return None

                text_features = self.generate_features.copy() if self.generate_features else None
                if text_features:
                    for renamed, original in columns_renaming.items():
                        if original in text_features:
                            text_features.remove(original)
                            text_features.append(renamed)

                print(self.bundle.get("metrics_start"))
                with Spinner():
                    self._check_train_and_eval_target_distribution(y_sorted, fitting_eval_set_dict)

                    date_col = self._get_date_column(search_keys)
                    has_date = date_col is not None and date_col in validated_X.columns
                    model_task_type = self.model_task_type or define_task(y_sorted, has_date, self.logger, silent=True)
                    cat_features = list(set(client_cat_features + cat_features_from_backend))
                    has_time = has_date and isinstance(_cv, TimeSeriesSplit) or isinstance(_cv, BlockedTimeSeriesSplit)
                    baseline_cat_features = [f for f in cat_features if f in fitting_X.columns]
                    enriched_cat_features = [f for f in cat_features if f in fitting_enriched_X.columns]
                    if len(enriched_cat_features) < len(cat_features):
                        missing_cat_features = [f for f in cat_features if f not in fitting_enriched_X.columns]
                        self.logger.warning(f"Some cat_features were not found in enriched_X: {missing_cat_features}")

                    _, metric, multiplier = define_scorer(model_task_type, scoring)

                    # Ensemble scores may contain NaNs; drop those rows from train/eval before
                    # baseline and enriched metrics so uplift is computed on the same sample.
                    ensemble_score_column = self._get_ensemble_score_column(fitting_X, fitting_enriched_X)
                    if ensemble_score_column is not None:
                        (
                            fitting_enriched_X,
                            enriched_y_sorted,
                            fitting_X,
                            y_sorted,
                            groups,
                        ) = self._drop_rows_missing_score(
                            ensemble_score_column,
                            fitting_enriched_X,
                            enriched_y_sorted,
                            fitting_X,
                            y_sorted,
                            groups,
                        )
                        for idx, eval_tuple in list(fitting_eval_set_dict.items()):
                            eval_X_sorted, eval_y_sorted, enriched_eval_X_sorted, enriched_eval_y_sorted = eval_tuple
                            (
                                enriched_eval_X_sorted,
                                enriched_eval_y_sorted,
                                eval_X_sorted,
                                eval_y_sorted,
                            ) = self._drop_rows_missing_score(
                                ensemble_score_column,
                                enriched_eval_X_sorted,
                                enriched_eval_y_sorted,
                                eval_X_sorted,
                                eval_y_sorted,
                            )
                            fitting_eval_set_dict[idx] = (
                                eval_X_sorted,
                                eval_y_sorted,
                                enriched_eval_X_sorted,
                                enriched_eval_y_sorted,
                            )

                    # 1 If client features are presented - fit and predict with KFold estimator
                    # on etalon features and calculate baseline metric
                    baseline_estimator = None
                    baseline_cv_result = None
                    updating_shaps = None
                    custom_loss_add_params = get_additional_params_custom_loss(
                        self.loss, model_task_type, logger=self.logger
                    )
                    if fitting_X.shape[1] > 0:
                        self.logger.info(
                            f"Calculate baseline {metric} on train client features: {fitting_X.columns.to_list()}"
                        )
                        baseline_estimator = EstimatorWrapper.create(
                            estimator,
                            self.logger,
                            model_task_type,
                            _cv,
                            scoring=scoring,
                            cat_features=baseline_cat_features,
                            add_params=custom_loss_add_params,
                            groups=groups,
                            text_features=text_features,
                            has_time=has_time,
                        )
                        baseline_cv_result = baseline_estimator.cross_val_predict(
                            fitting_X, y_sorted, self.baseline_score_column
                        )
                        if baseline_cv_result.metric is None:
                            self.logger.info(
                                f"Baseline {metric} on train client features is None (maybe all features was removed)"
                            )
                            baseline_estimator = None
                        else:
                            self.logger.info(
                                f"Baseline {metric} on train client features: {baseline_cv_result.get_display_metric()}"
                            )
                        updating_shaps = baseline_cv_result.shap_values

                    # 2 Fit and predict with KFold estimator on enriched tds
                    # and calculate final metric (and uplift)
                    uplift = None
                    uplift_perc = None
                    enriched_estimator = None
                    enriched_cv_result = None

                    def evaluate_enriched(score_column, description: str):
                        wrapper = EstimatorWrapper.create(
                            estimator,
                            self.logger,
                            model_task_type,
                            _cv,
                            scoring=scoring,
                            cat_features=enriched_cat_features,
                            add_params=custom_loss_add_params,
                            groups=groups,
                            text_features=text_features,
                            has_time=has_time,
                        )
                        cv_result = wrapper.cross_val_predict(fitting_enriched_X, enriched_y_sorted, score_column)
                        if cv_result.metric is None:
                            self.logger.warning(f"Enriched {metric} {description} is None")
                            return None, cv_result, None, None
                        self.logger.info(f"Enriched {metric} {description}: {cv_result.get_display_metric()}")
                        sample_uplift = None
                        sample_uplift_perc = None
                        if baseline_cv_result is not None and baseline_cv_result.metric is not None:
                            sample_uplift = (cv_result.metric - baseline_cv_result.metric) * multiplier
                            sample_uplift_perc = sample_uplift / abs(baseline_cv_result.metric) * 100
                        return wrapper, cv_result, sample_uplift, sample_uplift_perc

                    if ensemble_score_column is not None:
                        self.logger.info(
                            f"Only ensemble model returned; calculate enriched {metric} via roc_auc "
                            f"on ensemble score column: {ensemble_score_column}"
                        )
                        (
                            enriched_estimator,
                            enriched_cv_result,
                            uplift,
                            uplift_perc,
                        ) = evaluate_enriched(
                            ensemble_score_column,
                            f"on ensemble score column {ensemble_score_column}",
                        )
                        updating_shaps = enriched_cv_result.shap_values
                    elif set(fitting_X.columns) != set(fitting_enriched_X.columns):
                        self.logger.info(
                            f"Calculate enriched {metric} on train combined "
                            f"features: {fitting_enriched_X.columns.to_list()}"
                        )
                        (
                            enriched_estimator,
                            enriched_cv_result,
                            uplift,
                            uplift_perc,
                        ) = evaluate_enriched(None, "on train combined features")
                        updating_shaps = enriched_cv_result.shap_values

                    train_metrics = {
                        self.bundle.get("quality_metrics_segment_header"): self.bundle.get(
                            "quality_metrics_train_segment"
                        ),
                        # self.bundle.get("quality_metrics_rows_header"): _num_samples(effective_X),
                        # Show actually used for metrics dataset size
                        self.bundle.get("quality_metrics_rows_header"): _num_samples(fitting_X),
                    }
                    if model_task_type in [ModelTaskType.BINARY, ModelTaskType.REGRESSION] and is_numeric_dtype(
                        y_sorted
                    ):
                        train_metrics[self.bundle.get("quality_metrics_mean_target_header")] = round(
                            # np.mean(validated_y), 4
                            np.mean(y_sorted),
                            4,
                        )
                    put_cv_metric(
                        train_metrics,
                        "quality_metrics_baseline_header",
                        "quality_metrics_baseline_std_header",
                        baseline_cv_result,
                        metric,
                        self.bundle,
                    )
                    put_cv_metric(
                        train_metrics,
                        "quality_metrics_enriched_header",
                        "quality_metrics_enriched_std_header",
                        enriched_cv_result,
                        metric,
                        self.bundle,
                    )
                    if uplift is not None:
                        train_metrics[self.bundle.get("quality_metrics_uplift_header")] = round(uplift, 3)
                        train_metrics[self.bundle.get("quality_metrics_uplift_perc_header")] = (
                            f"{round(uplift_perc, 1)}%"
                        )
                    metrics = [train_metrics]

                    # 3 If eval_set is presented - fit final model on train enriched data and score each
                    # validation dataset and calculate final metric (and uplift)
                    # max_initial_eval_set_hit_rate = self._search_task.get_max_initial_eval_set_hit_rate_v2()
                    if len(fitting_eval_set_dict) > 0:
                        for idx in fitting_eval_set_dict.keys():
                            (
                                eval_X_sorted,
                                eval_y_sorted,
                                enriched_eval_X_sorted,
                                enriched_eval_y_sorted,
                            ) = fitting_eval_set_dict[idx]

                            if eval_y_sorted.isna().all():
                                # Skip OOT eval set
                                continue

                            if baseline_estimator is not None:
                                self.logger.info(
                                    f"Calculate baseline {metric} on eval set {idx + 1} "
                                    f"on client features: {eval_X_sorted.columns.to_list()}"
                                )
                                etalon_eval_results = baseline_estimator.calculate_metric(
                                    eval_X_sorted, eval_y_sorted, self.baseline_score_column
                                )
                                self.logger.info(
                                    "Baseline {} on eval set {} client features: {}".format(
                                        metric, idx + 1, etalon_eval_results.get_display_metric()
                                    )
                                )
                            else:
                                etalon_eval_results = None

                            if enriched_estimator is not None:
                                self.logger.info(
                                    f"Calculate enriched {metric} on eval set {idx + 1} "
                                    f"on combined features: {enriched_eval_X_sorted.columns.to_list()}"
                                )
                                enriched_eval_results = enriched_estimator.calculate_metric(
                                    enriched_eval_X_sorted, enriched_eval_y_sorted, ensemble_score_column
                                )
                                self.logger.info(
                                    "Enriched {} on eval set {} combined features: {}".format(
                                        metric, idx + 1, enriched_eval_results.get_display_metric()
                                    )
                                )
                            else:
                                enriched_eval_results = None

                            if (
                                etalon_eval_results is not None
                                and etalon_eval_results.metric is not None
                                and enriched_eval_results is not None
                                and enriched_eval_results.metric is not None
                            ):
                                eval_uplift = (enriched_eval_results.metric - etalon_eval_results.metric) * multiplier
                                eval_uplift_perc = eval_uplift / abs(etalon_eval_results.metric) * 100
                            else:
                                eval_uplift = None
                                eval_uplift_perc = None

                            eval_metrics = {
                                self.bundle.get("quality_metrics_segment_header"): self.bundle.get(
                                    "quality_metrics_eval_segment"
                                ).format(idx + 1),
                                self.bundle.get("quality_metrics_rows_header"): _num_samples(
                                    # Use actually used for metrics dataset
                                    eval_X_sorted
                                ),
                            }
                            if model_task_type in [ModelTaskType.BINARY, ModelTaskType.REGRESSION] and is_numeric_dtype(
                                eval_y_sorted
                            ):
                                eval_metrics[self.bundle.get("quality_metrics_mean_target_header")] = round(
                                    # Use actually used for metrics dataset
                                    np.mean(eval_y_sorted),
                                    4,
                                )
                            put_cv_metric(
                                eval_metrics,
                                "quality_metrics_baseline_header",
                                "quality_metrics_baseline_std_header",
                                etalon_eval_results,
                                metric,
                                self.bundle,
                            )
                            put_cv_metric(
                                eval_metrics,
                                "quality_metrics_enriched_header",
                                "quality_metrics_enriched_std_header",
                                enriched_eval_results,
                                metric,
                                self.bundle,
                            )
                            if eval_uplift is not None:
                                eval_metrics[self.bundle.get("quality_metrics_uplift_header")] = round(eval_uplift, 3)
                                eval_metrics[self.bundle.get("quality_metrics_uplift_perc_header")] = (
                                    f"{round(eval_uplift_perc, 1)}%"
                                )

                            metrics.append(eval_metrics)

                    if updating_shaps is not None:
                        decoded_X = self._decode_id_columns(fitting_X)
                        self._update_shap_values(decoded_X, updating_shaps, silent=not internal_call)

                    metrics_df = pd.DataFrame(metrics)
                    mean_target_hdr = self.bundle.get("quality_metrics_mean_target_header")
                    if mean_target_hdr in metrics_df.columns:
                        metrics_df[mean_target_hdr] = metrics_df[mean_target_hdr].astype("float64")
                    do_without_pandas_limits(
                        lambda: self.logger.info(f"Metrics calculation finished successfully:\n{metrics_df}")
                    )

                    uplift_col = self.bundle.get("quality_metrics_uplift_header")
                    date_column = self._get_date_column(search_keys)
                    if (
                        uplift_col in metrics_df.columns
                        and (metrics_df[uplift_col] < 0).any()
                        and model_task_type == ModelTaskType.REGRESSION
                        and self.cv not in [CVType.time_series, CVType.blocked_time_series]
                        and date_column is not None
                        and is_time_series(validated_X, date_column)
                    ):
                        msg = self.bundle.get("metrics_negative_uplift_without_cv")
                        self.logger.warning(msg)
                        self.__display_support_link(msg)
                    elif uplift_col in metrics_df.columns and (metrics_df[uplift_col] < 0).any():
                        self.logger.warning("Uplift is negative")

                    self.metrics_raw = metrics_df
                    self.metrics_metric_name = metric
                    return format_metrics_for_display(metrics_df, metric, self.bundle)
            except Exception as e:
                error_message = "Failed to calculate metrics" + (
                    " with validation error" if isinstance(e, ValidationError) else ""
                )
                self.logger.exception(error_message)
                if len(e.args) > 0 and (
                    "You have reached the quota limit of trial data usage" in str(e.args[0])
                    or "Current user hasn't access to trial features" in str(e.args[0])
                ):
                    self.__display_support_link(self.bundle.get("trial_quota_limit_riched"))
                elif isinstance(e, ValidationError):
                    self._dump_python_libs()
                    self._show_error(str(e))
                    if self.raise_validation_error:
                        raise e
                else:
                    if not internal_call:
                        self._dump_python_libs()
                        self.__display_support_link()
                    raise e
            finally:
                self.logger.info(f"Calculating metrics elapsed time: {time.time() - start_time}")

    @staticmethod
    def _ensure_pyarrow_available() -> None:
        import_pyarrow_modules()

    def _get_trace_id(self):
        if get_mdc_fields().get("correlation_id") is not None:
            return get_mdc_fields().get("correlation_id")
        return int(time.time() * 1000)

    def _get_autodetected_search_keys(self):
        if self.autodetected_search_keys is None and self._search_task is not None:
            if self.add_info is not None and self.add_info.autodetected_search_keys is not None:
                self.autodetected_search_keys = self.add_info.autodetected_search_keys
            else:
                meta = self._search_task.get_file_metadata(self._get_trace_id())
                autodetected_search_keys = meta.autodetectedSearchKeys or {}
                self.autodetected_search_keys = {k: SearchKey[v] for k, v in autodetected_search_keys.items()}

        return self.autodetected_search_keys

    def _add_autodetected_search_keys(self, adding_search_keys: dict[str, SearchKey]):
        if self.autodetected_search_keys is None:
            self.autodetected_search_keys = dict()
        self.autodetected_search_keys.update(adding_search_keys)
        self.add_info.autodetected_search_keys = self.autodetected_search_keys
        return self.autodetected_search_keys

    def _get_fit_search_keys_with_original_names(self) -> dict[str, SearchKey]:
        fit_search_keys: dict[str, SearchKey] = {}
        if self.fit_search_keys is not None:
            renaming = self.fit_columns_renaming or {}
            fit_search_keys = {renaming.get(k, k): v for k, v in self.fit_search_keys.items()}
        elif self._search_task is not None:
            meta = self._search_task.get_file_metadata(self._get_trace_id())
            for column in meta.columns:
                # TODO check for EMAIL->HEM and multikeys
                search_key_type = SearchKey.from_meaning_type(column.meaningType)
                if search_key_type is not None:
                    fit_search_keys[column.originalName] = search_key_type
        # Autodetected keys (e.g. POSTAL_CODE) are omitted from constructor search_keys on restore.
        for name, key_type in (self._get_autodetected_search_keys() or {}).items():
            if name not in fit_search_keys:
                fit_search_keys[name] = key_type
        return fit_search_keys

    def _select_features_by_psi(
        self,
        X: pd.DataFrame | pd.Series | np.ndarray,
        y: pd.DataFrame | pd.Series | np.ndarray | list,
        eval_set: list[tuple] | tuple | None,
        stability_threshold: float,
        stability_agg_func: Callable,
        cv: BaseCrossValidator | CVType | str | None = None,
        estimator=None,
        exclude_features_sources: list[str] | None = None,
        exclude_features: list[str] | None = None,
        progress_bar: bool = True,
        progress_callback: Callable | None = None,
    ):
        if self._has_single_ensemble_score():
            self.logger.info("Skip OOT PSI stability check for single ensemble score")
            return
        search_keys = self.search_keys.copy()
        search_keys.update(self._get_autodetected_search_keys())
        validated_X, _, validated_eval_set = self._validate_train_eval(X, y, eval_set)
        if isinstance(X, np.ndarray):
            search_keys = {str(k): v for k, v in search_keys.items()}

        date_column = self._get_date_column(search_keys)
        has_date = date_column is not None and date_column in validated_X.columns
        if not has_date:
            self.logger.info("No date column for PSI calculation")
            return
        if not validated_eval_set and validated_X[date_column].nunique() <= 1:
            self.logger.warning("Constant date for train PSI calculation")
            return
        if self.cv is not None and self.cv.is_time_series():
            self.logger.warning("Time series CV is not supported for PSI calculation")
            return

        cat_features_from_backend = self.__get_categorical_features()
        client_cat_features, search_keys_for_metrics = self._get_and_validate_client_cat_features(
            estimator, validated_X, search_keys
        )
        if self.id_columns and self.id_columns_encoder is not None:
            if cat_features_from_backend:
                cat_features_from_backend = [
                    c for c in cat_features_from_backend if c not in self.id_columns_encoder.feature_names_in_
                ]
            if client_cat_features:
                client_cat_features = [
                    c for c in client_cat_features if c not in self.id_columns_encoder.feature_names_in_
                ]
        search_keys_for_metrics = self._collect_search_keys_for_metrics(
            search_keys, validated_X, search_keys_for_metrics
        )

        prepared_data = self._get_cached_enriched_data(
            X=X,
            y=y,
            eval_set=eval_set,
            exclude_features_sources=exclude_features_sources,
            exclude_features=exclude_features,
            remove_outliers_calc_metrics=False,
            cv_override=cv,
            search_keys_for_metrics=search_keys_for_metrics,
            progress_bar=progress_bar,
            progress_callback=progress_callback,
            client_cat_features=client_cat_features,
        )
        if prepared_data is None:
            return None

        (
            validated_X,
            _,
            _,
            fitting_enriched_X,
            enriched_y_sorted,
            fitting_eval_set_dict,
            search_keys,
            _,
            _,
            columns_renaming,
            eval_set_dates,
            train_dates,
        ) = prepared_data

        model_task_type = self.model_task_type or define_task(enriched_y_sorted, has_date, self.logger, silent=True)
        cat_features = self._get_cat_features_for_psi(
            client_cat_features=client_cat_features,
            cat_features_from_backend=cat_features_from_backend,
            search_keys=search_keys,
            columns_renaming=columns_renaming,
        )

        # Drop unstable features
        unstable_features = self._check_stability(
            validated_X,
            validated_eval_set,
            fitting_enriched_X,
            enriched_y_sorted,
            fitting_eval_set_dict,
            eval_set_dates,
            train_dates,
            search_keys,
            stability_threshold,
            stability_agg_func,
            cat_features,
            model_task_type,
        )

        if unstable_features:
            msg = f"{len(unstable_features)} feature(s) are unstable: {unstable_features} and will be dropped"
            self.logger.warning(msg)
            print(msg)

    def _check_stability(
        self,
        X: pd.DataFrame,
        eval_set: list[tuple[pd.DataFrame, pd.Series]],
        enriched_X: pd.DataFrame,
        y: pd.Series | None,
        enriched_eval_set: dict[int, tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]],
        eval_set_dates: dict[int, pd.Series],
        train_dates: pd.Series | None,
        search_keys: dict[str, SearchKey],
        stability_threshold: float,
        stability_agg_func: str | None,
        cat_features: list[str],
        model_task_type: ModelTaskType,
    ) -> list[str]:
        date_column = self._get_date_column(search_keys)
        if not eval_set:
            self.logger.info("No eval set. Calculating feature PSI on train intervals")
            train_df = self._train_interval_psi_frame(enriched_X, y, train_dates, date_column)
            if train_df is None:
                return []
            return self._drop_unstable_by_psi(
                train_df,
                None,
                cat_features,
                date_column,
                model_task_type,
                stability_agg_func,
                stability_threshold,
            )

        # Find latest eval set or earliest if all eval sets are before train set
        date_converter = DateTimeConverter(
            date_column, self.date_format, self.logger, self.bundle, generate_cyclical_features=False
        )

        x_date = date_converter.to_date_ms(X).dropna()
        if len(x_date) == 0:
            self.logger.warning("Empty date column in X")
            return []

        main_min_date = x_date.min()

        # Find minimum date for each eval_set and compare with main dataset
        eval_dates = []
        for i, (eval_x, _) in enumerate(eval_set):
            if date_column not in eval_x.columns:
                self.logger.warning(f"Date column not found in eval_set {i + 1}")
                continue
            eval_x_date = date_converter.to_date_ms(eval_x).dropna()
            if len(eval_x_date) < 1000:
                self.logger.warning(f"Eval_set {i} has less than 1000 rows. It will be ignored for stability check")
                continue
            if i not in enriched_eval_set:
                self.logger.warning(f"Enriched eval_set {i} not found. It will be ignored for stability check")
                continue
            if len(enriched_eval_set[i][2]) < 1000:
                self.logger.warning(
                    f"Enriched eval_set {i} has less than 1000 rows. It will be ignored for stability check"
                )
                continue

            eval_min_date = eval_x_date.min()
            eval_max_date = eval_x_date.max()
            if eval_min_date == eval_max_date:
                # TODO temporary skip this case, then use rows order for constant date
                self.logger.warning(f"Eval_set {i} has constant date. It will be ignored for stability check")
                continue
            eval_dates.append((i, eval_min_date, eval_max_date))

        if not eval_dates:
            self.logger.warning("There are no correct eval_sets for stability check")
            return []

        # Check if any eval_set has minimum date >= main dataset minimum date
        later_eval_sets = [(i, min_date, max_date) for i, min_date, max_date in eval_dates if min_date >= main_min_date]

        if later_eval_sets:
            # If there are eval_sets with date >= main date, choose the one with highest maximum date
            selected_eval_set_idx = max(later_eval_sets, key=lambda x: x[2])[0]
        else:
            # If all eval_sets have dates < main date, choose the one with lowest minimux date
            selected_eval_set_idx = max(eval_dates, key=lambda x: x[1])[0]

        checking_eval_set = enriched_eval_set[selected_eval_set_idx]
        checking_eval_set_df = self._with_target(checking_eval_set[2], checking_eval_set[1])
        reference_df = self._with_target(enriched_X, y)
        self.logger.info(f"Calculating feature PSI of eval set {selected_eval_set_idx + 1} against train")
        return self._drop_unstable_by_psi(
            checking_eval_set_df,
            reference_df,
            cat_features,
            date_column,
            model_task_type,
            stability_agg_func,
            stability_threshold,
        )

    def _train_interval_psi_frame(
        self,
        enriched_X: pd.DataFrame,
        y: pd.Series | None,
        train_dates: pd.Series | None,
        date_column: str | None,
    ) -> pd.DataFrame | None:
        if train_dates is None or len(train_dates) != len(enriched_X):
            self.logger.warning("Train dates are missing or not aligned with enriched train for PSI calculation")
            return None
        date_converter = DateTimeConverter(
            date_column, self.date_format, self.logger, self.bundle, generate_cyclical_features=False
        )
        dates_ms = date_converter.to_date_ms(train_dates.to_frame(name=date_column))
        if dates_ms.nunique(dropna=True) <= 1:
            self.logger.warning("Constant date for train PSI calculation")
            return None
        frame = enriched_X.copy()
        frame[date_column] = dates_ms.to_numpy()
        if y is not None and not y.isna().all():
            frame[TARGET] = y.to_numpy()
        return frame

    def _with_target(self, df: pd.DataFrame, target: pd.Series | None) -> pd.DataFrame:
        if target is None or target.isna().all():
            return df
        with_target = df.copy()
        with_target[TARGET] = target.to_numpy()
        return with_target

    def _drop_unstable_by_psi(
        self,
        current_df: pd.DataFrame,
        reference_df: pd.DataFrame | None,
        cat_features: list[str],
        date_column: str | None,
        model_task_type: ModelTaskType,
        stability_agg_func: str | None,
        stability_threshold: float,
    ) -> list[str]:
        cat_features = [column for column in cat_features if column in current_df.columns]

        psi_values_sparse = calculate_sparsity_psi(
            current_df,
            cat_features,
            date_column,
            self.logger,
            model_task_type,
            reference_df=reference_df,
        )

        self.logger.info(f"PSI values by sparsity: {psi_values_sparse}")

        unstable_by_sparsity = [
            feature
            for feature, psi in psi_values_sparse.items()
            if self._psi_exceeds_threshold(psi, stability_threshold)
        ]
        if unstable_by_sparsity:
            self.logger.info(f"Unstable by sparsity features ({stability_threshold}): {sorted(unstable_by_sparsity)}")

        psi_values = calculate_features_psi(
            current_df,
            cat_features,
            date_column,
            self.logger,
            model_task_type,
            stability_agg_func,
            reference_df=reference_df,
        )

        self.logger.info(f"PSI values by value: {psi_values}")

        unstable_by_value = [
            feature for feature, psi in psi_values.items() if self._psi_exceeds_threshold(psi, stability_threshold)
        ]
        if unstable_by_value:
            self.logger.info(f"Unstable by value features ({stability_threshold}): {sorted(unstable_by_value)}")

        renaming = self.fit_columns_renaming or {}
        self.psi_values = {}
        for feature, psi_value in psi_values.items():
            for alias in self._column_name_aliases([feature], renaming):
                self.psi_values[alias] = psi_value

        keepers = self._psi_stability_keepers()
        all_unstable = set(unstable_by_sparsity + unstable_by_value)
        kept_unstable = sorted({renaming.get(f, f) for f in all_unstable if f in keepers})
        if kept_unstable:
            self.logger.info(f"Unstable features kept in the report: {kept_unstable}")

        dropped = sorted({renaming.get(f, f) for f in all_unstable if f not in keepers})
        self.unstable_features = self._column_name_aliases(dropped, renaming)
        return dropped

    def _update_shap_values(self, df: pd.DataFrame, new_shaps: dict[str, float], silent: bool = False):
        renaming = self.fit_columns_renaming or {}
        self.logger.info(f"Updating SHAP values: {new_shaps}")
        new_shaps = {
            renaming.get(feature, feature): _round_shap_value(shap)
            for feature, shap in new_shaps.items()
            if feature in self.feature_names_ or renaming.get(feature, feature) in self.feature_names_
        }
        self.__prepare_feature_importances(df, new_shaps)

        if not silent and self.features_info_display_handle is not None:
            try:
                _ = get_ipython()  # type: ignore

                display_html_dataframe(
                    self.features_info,
                    self._features_info_without_links,
                    self.bundle.get("relevant_features_header").format(len(self.feature_names_)),
                    display_handle=self.features_info_display_handle,
                )
            except (ImportError, NameError):
                pass
        if not silent and self.data_sources_display_handle is not None:
            try:
                _ = get_ipython()  # type: ignore

                display_html_dataframe(
                    self.relevant_data_sources,
                    self._relevant_data_sources_wo_links,
                    self.bundle.get("relevant_data_sources_header"),
                    display_handle=self.data_sources_display_handle,
                )
            except (ImportError, NameError):
                pass
        if not silent and self.autofe_features_display_handle is not None:
            try:
                _ = get_ipython()  # type: ignore
                autofe_descriptions_df = self.get_autofe_features_description()
                if autofe_descriptions_df is not None:
                    display_html_dataframe(
                        df=autofe_descriptions_df,
                        internal_df=autofe_descriptions_df,
                        header=self.bundle.get("autofe_descriptions_header"),
                        display_handle=self.autofe_features_display_handle,
                    )
            except (ImportError, NameError):
                pass
        if not silent and self.report_button_handle is not None:
            try:
                _ = get_ipython()  # type: ignore

                self.__show_report_button(display_handle=self.report_button_handle)
            except (ImportError, NameError):
                pass

    def _check_train_and_eval_target_distribution(self, y, eval_set_dict):
        y_series = pd.Series(y)
        if is_numeric_dtype(y_series):
            to_sample = lambda s: np.asarray(s, dtype=float)
        else:
            categories = pd.Categorical(y_series).categories
            to_sample = lambda s: pd.Categorical(s, categories=categories).codes.astype(float)

        y_sample = to_sample(y_series)
        uneven_distribution = any(
            ks_2samp(y_sample, to_sample(eval_y))[1] < 0.05 for _, eval_y, _, _ in eval_set_dict.values()
        )
        if uneven_distribution:
            msg = self.bundle.get("uneven_eval_target_distribution")
            print(msg)
            self.logger.warning(msg)

    def _has_features_with_commercial_schema(
        self,
        commercial_schema: str,
        exclude_features_sources: list[str] | None,
        exclude_features: list[str] | None = None,
    ) -> bool:
        return (
            len(
                self._get_features_with_commercial_schema(commercial_schema, exclude_features_sources, exclude_features)
            )
            > 0
        )

    def _get_features_with_commercial_schema(
        self,
        commercial_schema: str,
        exclude_features_sources: list[str] | None,
        exclude_features: list[str] | None = None,
    ) -> list[str]:
        excluded = self._columns_to_exclude(exclude_features_sources, exclude_features)
        if excluded:
            filtered_features_info = self._internal_features_info[
                ~self._internal_features_info[self.bundle.get("features_info_name")].isin(excluded)
            ]
        else:
            filtered_features_info = self._internal_features_info
        return list(
            filtered_features_info.loc[
                filtered_features_info[self.bundle.get("features_info_commercial_schema")] == commercial_schema,
                self.bundle.get("features_info_name"),
            ].values
        )

    def _has_paid_features(
        self,
        exclude_features_sources: list[str] | None,
        exclude_features: list[str] | None = None,
    ) -> bool:
        return self._has_features_with_commercial_schema(
            CommercialSchema.PAID.value, exclude_features_sources, exclude_features
        )

    def _is_input_same_as_fit(
        self,
        X: pd.DataFrame | pd.Series | np.ndarray | None = None,
        y: pd.DataFrame | pd.Series | np.ndarray | list | None = None,
        eval_set: list[tuple] | None = None,
    ) -> tuple:
        if X is None:
            return True, self.X, self.y, self.eval_set

        checked_eval_set = self._check_eval_set(eval_set, X)

        if (
            X is self.X
            and y is self.y
            and (
                (checked_eval_set == [] and self.eval_set == [])
                or (
                    len(checked_eval_set) == len(self.eval_set)
                    and all(
                        [
                            eval_x is self_eval_x and eval_y is self_eval_y
                            for ((eval_x, eval_y), (self_eval_x, self_eval_y)) in zip(checked_eval_set, self.eval_set)
                        ]
                    )
                )
            )
        ):
            return True, self.X, self.y, self.eval_set
        else:
            self.logger.info("Passed X, y and eval_set that differs from passed on fit. Transform will be used")
            return False, X, y, checked_eval_set

    def _find_fit_dataset_index(self, X: pd.DataFrame) -> int | None:
        if self.X is not None and X is self.X:
            return 0
        for i, (eval_x, _) in enumerate(self.eval_set or []):
            if X is eval_x:
                return i + 1
        return None

    def __enrich_df_with_fit_features(
        self,
        rows_to_drop: pd.DataFrame | None = None,
        left_columns: list[str] | None = None,
    ) -> tuple[pd.DataFrame, list[str], dict[str, SearchKey]] | None:
        if self._search_task is None:
            return None
        if self.fit_columns_renaming is None or self.fit_search_keys is None:
            return None
        if self.df_with_original_index is None and not self.__has_persisted_match_hashes():
            return None

        fit_features = self._search_task.get_all_initial_raw_features(self._get_trace_id(), metrics_calculation=True)
        if fit_features is None or len(fit_features) == 0:
            return None

        if rows_to_drop is not None:
            self.logger.info(f"Before dropping target outliers size: {len(fit_features)}")
            fit_features = fit_features[
                ~fit_features[ENTITY_SYSTEM_RECORD_ID].isin(rows_to_drop[ENTITY_SYSTEM_RECORD_ID])
            ]
            self.logger.info(f"After dropping target outliers size: {len(fit_features)}")

        generated_features = [self.fit_columns_renaming.get(c, c) for c in (self.fit_generated_features or [])]
        search_keys = {self.fit_columns_renaming.get(k, k): v for k, v in self.fit_search_keys.items()}

        if self.df_with_original_index is None:
            return fit_features.rename(columns=self.fit_columns_renaming), generated_features, search_keys

        left = self.df_with_original_index
        if left_columns is not None:
            left = left.loc[:, left_columns]
            join_keys = {ENTITY_SYSTEM_RECORD_ID, SYSTEM_RECORD_ID, EVAL_SET_INDEX}
            client_cols = set(self.df_with_original_index.columns) - join_keys
            right_keep = [c for c in fit_features.columns if c not in client_cols]
            if len(right_keep) < len(fit_features.columns):
                fit_features = fit_features.loc[:, right_keep]

        enriched_Xy = self.__enrich(
            left,
            fit_features,
            how="inner",
            drop_system_record_id=False,
        )
        enriched_Xy = enriched_Xy.rename(columns=self.fit_columns_renaming)
        return enriched_Xy, generated_features, search_keys

    def __has_persisted_match_hashes(self) -> bool:
        if self.add_info is None:
            return False
        entity_ids = self.add_info.transform_match_entity_ids
        hashes = self.add_info.transform_match_hashes
        return bool(entity_ids) and bool(hashes) and len(entity_ids) == len(hashes)

    def __reuse_match_columns(self, df: pd.DataFrame, search_keys: dict[str, SearchKey]) -> list[str] | None:
        if self._search_task is None:
            return None
        features_for_transform = [
            f
            for f in self._search_task.get_features_for_transform()
            if f not in get_derived_search_key_columns(search_keys)
        ]
        renaming = self.fit_columns_renaming or {}
        reverse = {v: k for k, v in renaming.items()}
        resolved: list[str] = []
        for feature in features_for_transform:
            col = feature if feature in df.columns else reverse.get(feature)
            if col is None or col not in df.columns:
                self.logger.info(f"Skip persisting transform match hashes: missing column {feature}")
                return None
            if col not in search_keys:
                resolved.append(col)
        match_cols = self.__transform_match_columns(search_keys, resolved)
        missing = [c for c in match_cols if c not in df.columns]
        if missing:
            self.logger.info(f"Skip persisting transform match hashes: missing columns {missing}")
            return None
        return match_cols

    def __persist_transform_match_hashes(self) -> None:
        if self.add_info is None or self.df_with_original_index is None or self._search_task is None:
            return
        if ENTITY_SYSTEM_RECORD_ID not in self.df_with_original_index.columns:
            return
        match_cols = self.__reuse_match_columns(
            self.df_with_original_index,
            self._fit_match_search_keys or self.fit_search_keys or {},
        )
        if not match_cols:
            return
        match_hash = pd.util.hash_pandas_object(self.df_with_original_index[match_cols], index=False).astype("float64")
        pairs = pd.DataFrame(
            {
                ENTITY_SYSTEM_RECORD_ID: self.df_with_original_index[ENTITY_SYSTEM_RECORD_ID].to_numpy(),
                MATCH_HASH: match_hash.to_numpy(),
            }
        )
        pairs = self.__dedupe_on(pairs, [ENTITY_SYSTEM_RECORD_ID])
        pairs = self.__dedupe_on(pairs, [MATCH_HASH])
        self.add_info.transform_match_entity_ids = [float(v) for v in pairs[ENTITY_SYSTEM_RECORD_ID].to_numpy()]
        self.add_info.transform_match_hashes = [float(v) for v in pairs[MATCH_HASH].to_numpy()]
        try:
            payload = pydantic_dump_method(self.add_info)(exclude_none=True)
            payload.pop("autodetected_search_keys", None)
            self._search_task.update_add_info(self._get_trace_id(), payload)
        except Exception:
            self.logger.exception("Failed to persist transform match hashes in add_info")

    def __persisted_hash_pairs(self) -> pd.DataFrame | None:
        if not self.__has_persisted_match_hashes():
            return None
        pairs = pd.DataFrame(
            {
                ENTITY_SYSTEM_RECORD_ID: self.add_info.transform_match_entity_ids,
                MATCH_HASH: self.add_info.transform_match_hashes,
            }
        )
        return self.__dedupe_on(pairs, [MATCH_HASH])

    @staticmethod
    def __transform_match_columns(search_keys: dict[str, SearchKey], features_for_transform: list[str]) -> list[str]:
        return sorted(dict.fromkeys(list(search_keys.keys()) + list(features_for_transform)))

    def __align_match_frame(self, source: pd.DataFrame, target: pd.DataFrame, cols: list[str]) -> pd.DataFrame | None:
        missing = [c for c in cols if c not in source.columns or c not in target.columns]
        if missing:
            self.logger.info(f"Match columns missing for fit reuse: {missing}")
            return None
        needs_cast = any(source[c].dtype != target[c].dtype for c in cols)
        # List indexing already materializes the subset; copy only when we have to astype.
        out = source[cols].copy() if needs_cast else source[cols]
        try:
            if needs_cast:
                for c in cols:
                    if out[c].dtype != target[c].dtype:
                        out[c] = out[c].astype(target[c].dtype)
        except (TypeError, ValueError) as e:
            self.logger.info(f"Failed to align match column dtypes for fit reuse: {e}")
            return None
        return out

    @staticmethod
    def __dedupe_on(df: pd.DataFrame, subset: list[str]) -> pd.DataFrame:
        duplicated = df.duplicated(subset=subset)
        if not duplicated.any():
            return df
        return df.loc[~duplicated]

    def __fit_feature_lookup(
        self,
        df_transform: pd.DataFrame,
        match_columns_hashed: list[str],
        feature_cols: list[str],
        enriched_Xy: pd.DataFrame,
    ) -> pd.DataFrame | None:
        if enriched_Xy is None or len(enriched_Xy) == 0:
            return None
        if not match_columns_hashed or not feature_cols:
            return None
        if ENTITY_SYSTEM_RECORD_ID not in enriched_Xy.columns:
            return None

        ads_cols = [c for c in feature_cols if c in enriched_Xy.columns]
        if not ads_cols:
            return None

        ads = self.__dedupe_on(enriched_Xy.loc[:, [ENTITY_SYSTEM_RECORD_ID] + ads_cols], [ENTITY_SYSTEM_RECORD_ID])
        covered_ids = ads[ENTITY_SYSTEM_RECORD_ID].to_numpy()

        if self.df_with_original_index is not None and ENTITY_SYSTEM_RECORD_ID in self.df_with_original_index.columns:
            key_cols = [c for c in match_columns_hashed if c in self.df_with_original_index.columns]
            if len(key_cols) != len(match_columns_hashed):
                return None
            fit_keys = self.df_with_original_index.loc[:, key_cols + [ENTITY_SYSTEM_RECORD_ID]]
            covered_mask = fit_keys[ENTITY_SYSTEM_RECORD_ID].isin(covered_ids)
            if not covered_mask.all():
                fit_keys = fit_keys.loc[covered_mask]
            fit_keys = self.__dedupe_on(fit_keys, [ENTITY_SYSTEM_RECORD_ID])
            if len(fit_keys) == 0:
                return None
            aligned = self.__align_match_frame(fit_keys, df_transform, match_columns_hashed)
            if aligned is None:
                return None
            match_hash = pd.util.hash_pandas_object(aligned, index=False).astype("float64")
            lookup = ads.set_index(ENTITY_SYSTEM_RECORD_ID).reindex(fit_keys[ENTITY_SYSTEM_RECORD_ID].to_numpy())
            lookup[MATCH_HASH] = match_hash.to_numpy()
            lookup.reset_index(drop=True, inplace=True)
            return self.__dedupe_on(lookup, [MATCH_HASH])

        pairs = self.__persisted_hash_pairs()
        if pairs is None:
            return None
        covered_mask = pairs[ENTITY_SYSTEM_RECORD_ID].isin(covered_ids)
        if not covered_mask.all():
            pairs = pairs.loc[covered_mask]
        if len(pairs) == 0:
            return None
        lookup = ads.set_index(ENTITY_SYSTEM_RECORD_ID).reindex(pairs[ENTITY_SYSTEM_RECORD_ID].to_numpy())
        lookup[MATCH_HASH] = pairs[MATCH_HASH].to_numpy()
        lookup.reset_index(drop=True, inplace=True)
        return self.__dedupe_on(lookup, [MATCH_HASH])

    def __unmatched_transform_mask(self, df: pd.DataFrame, lookup: pd.DataFrame | None) -> np.ndarray:
        if lookup is None or len(lookup) == 0 or MATCH_HASH not in lookup.columns:
            return np.ones(len(df), dtype=bool)
        return ~df[ENTITY_SYSTEM_RECORD_ID].isin(lookup[MATCH_HASH].to_numpy()).to_numpy()

    def __attach_fit_lookup(
        self,
        dest: pd.DataFrame,
        lookup: pd.DataFrame,
        exclude_features_sources: list[str] | None,
        exclude_features: list[str] | None = None,
    ) -> pd.DataFrame:
        feature_lookup = lookup.set_index(MATCH_HASH)
        overlap = [c for c in feature_lookup.columns if c in dest.columns]
        if overlap:
            feature_lookup = feature_lookup.drop(columns=overlap)
        columns_to_exclude = self._columns_to_exclude(exclude_features_sources, exclude_features)
        if columns_to_exclude:
            feature_lookup = feature_lookup.drop(columns=columns_to_exclude, errors="ignore")
        keys = dest[ENTITY_SYSTEM_RECORD_ID]
        for col in feature_lookup.columns:
            dest[col] = keys.map(feature_lookup[col])
        return dest

    def __check_transform_quota(self, row_count: int) -> bool:
        """Return False when transform should abort because of quota."""
        if row_count <= 0:
            return True
        transform_usage = self.rest_client.get_current_transform_usage(self._get_trace_id())
        self.logger.info(f"Current transform usage: {transform_usage}. Transforming {row_count} rows")
        if not transform_usage.has_limit:
            return True
        if row_count > transform_usage.rest_rows:
            rest_rows = max(transform_usage.rest_rows, 0)
            bundle_msg = (
                "transform_usage_warning_registered" if self.__is_registered else "transform_usage_warning_demo"
            )
            msg = self.bundle.get(bundle_msg).format(rest_rows, row_count)
            self.logger.warning(msg)
            print(msg)
            show_request_quote_button(is_registered=self.__is_registered)
            return False
        msg = self.bundle.get("transform_usage_info").format(transform_usage.limit, transform_usage.transformed_rows)
        self.logger.info(msg)
        print(msg)
        return True

    def __finalize_transform_result(
        self,
        result: pd.DataFrame,
        validated_Xy: pd.DataFrame,
        generated_features: list[str],
        columns_renaming: dict[str, str],
        search_keys: dict[str, SearchKey],
        keep_input: bool,
        add_fit_system_record_id: bool,
        metrics_calculation: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, str], list[str], dict[str, SearchKey]]:
        selecting_columns = self._selecting_input_and_generated_columns(
            validated_Xy,
            generated_features,
            keep_input,
            is_transform=True,
            metrics_calculation=metrics_calculation,
        )
        selecting_columns.extend(
            c
            for c in result.columns
            if c in self.feature_names_ and c not in selecting_columns and c not in validated_Xy.columns
        )
        if add_fit_system_record_id:
            selecting_columns.append(SORT_ID)

        selecting_columns = list(set(selecting_columns))
        # sorting: first columns from X, then generated features, then enriched features
        sorted_selecting_columns = [c for c in validated_Xy.columns if c in selecting_columns]
        for c in generated_features:
            if c in selecting_columns and c not in sorted_selecting_columns:
                sorted_selecting_columns.append(c)
        for c in result.columns:
            if c in selecting_columns and c not in sorted_selecting_columns:
                sorted_selecting_columns.append(c)

        self.logger.info(f"Transform sorted_selecting_columns: {sorted_selecting_columns}")

        result = result[sorted_selecting_columns]

        if self.country_added:
            result = result.drop(columns=COUNTRY, errors="ignore")

        if add_fit_system_record_id:
            result = result.rename(columns={SORT_ID: SYSTEM_RECORD_ID})

        return result, columns_renaming, generated_features, search_keys

    def __get_transform_from_fit(
        self,
        validated_X: pd.DataFrame,
        validated_y: pd.Series | None,
        fit_dataset_index: int,
        exclude_features_sources: list[str] | None,
        exclude_features: list[str] | None,
        keep_input: bool,
        add_fit_system_record_id: bool,
        metrics_calculation: bool = False,
        enriched: tuple[pd.DataFrame, list[str], dict[str, SearchKey]] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, str], list[str], dict[str, SearchKey]] | None:
        """Reuse fit enrichment for transform when X was already sent on fit.

        Returns None when coverage is incomplete (sampling/dedup) so the caller can
        fall back to a normal validation search.
        """
        if enriched is None:
            enriched = self.__enrich_df_with_fit_features()
        if enriched is None:
            return None
        enriched_Xy, generated_features, search_keys = enriched

        if EVAL_SET_INDEX in enriched_Xy.columns:
            enriched_Xy = enriched_Xy.loc[enriched_Xy[EVAL_SET_INDEX] == fit_dataset_index].copy()
        elif fit_dataset_index != 0:
            return None

        if len(enriched_Xy) != len(validated_X) or sorted(enriched_Xy.index.to_list()) != sorted(
            validated_X.index.to_list()
        ):
            self.logger.info(
                "Fit enrichment does not cover all transform rows "
                f"({len(enriched_Xy)} vs {len(validated_X)}) — falling back to transform"
            )
            return None

        system_cols = [
            TARGET,
            EVAL_SET_INDEX,
            SYSTEM_RECORD_ID,
            ENTITY_SYSTEM_RECORD_ID,
            SORT_ID,
            DateTimeConverter.DATETIME_COL,
        ]
        features_to_join = enriched_Xy.drop(
            columns=[c for c in system_cols if c in enriched_Xy.columns], errors="ignore"
        )
        overlap = [c for c in features_to_join.columns if c in validated_X.columns]
        features_to_join = features_to_join.drop(columns=overlap, errors="ignore")

        # Preserve input row order/index; coverage check above ensures 1:1 index alignment.
        result = validated_X.join(features_to_join, how="left")
        columns_to_exclude = self._columns_to_exclude(exclude_features_sources, exclude_features)
        if columns_to_exclude:
            result = result.drop(columns=columns_to_exclude, errors="ignore")

        validated_Xy = validated_X.copy()
        if validated_y is not None:
            validated_Xy[TARGET] = validated_y
            result[TARGET] = validated_y

        if add_fit_system_record_id and SYSTEM_RECORD_ID in enriched_Xy.columns:
            result[SORT_ID] = enriched_Xy[SYSTEM_RECORD_ID]

        self.logger.info(
            f"Reusing fit enrichment for transform (dataset index {fit_dataset_index}), skipping validation search"
        )
        return self.__finalize_transform_result(
            result,
            validated_Xy,
            generated_features,
            dict(self.fit_columns_renaming),
            search_keys,
            keep_input,
            add_fit_system_record_id,
            metrics_calculation=metrics_calculation,
        )

    def _get_cv_and_groups(
        self,
        X: pd.DataFrame,
        cv_override: BaseCrossValidator | CVType | str | None,
        search_keys: dict[str, SearchKey],
    ) -> tuple[BaseCrossValidator, np.ndarray] | None:
        _cv = cv_override or self.cv
        group_columns = sorted(self._get_group_columns(X, search_keys))
        groups = None

        if not isinstance(_cv, BaseCrossValidator):
            date_column = self._get_date_column(search_keys)
            date_series = X[date_column] if date_column is not None and date_column in X.columns else None
            _cv, groups = CVConfig(
                _cv, date_series, self.random_state, self._search_task.get_shuffle_kfold(), group_columns=group_columns
            ).get_cv_and_groups(X)
        else:
            from sklearn import __version__ as sklearn_version

            try:
                from sklearn.model_selection._split import GroupsConsumerMixin

                if isinstance(_cv, GroupsConsumerMixin):
                    groups = get_groups(X, group_columns)
            except ImportError:
                print(f"WARNING: Unsupported scikit-learn version {sklearn_version}. Restart kernel and try again")
                self.logger.exception(
                    f"Failed to import GroupsConsumerMixin to check CV. Version of sklearn: {sklearn_version}"
                )

        return _cv, groups

    def _get_and_validate_client_cat_features(
        self, estimator: Any | None, X: pd.DataFrame, search_keys: dict[str, SearchKey]
    ) -> tuple[list[str] | None, list[str]]:
        cat_features = []
        search_keys_for_metrics = []
        if (
            estimator is not None
            and hasattr(estimator, "get_param")
            and hasattr(estimator, "_init_params")
            and estimator.get_param("cat_features") is not None
        ):
            estimator_cat_features = estimator.get_param("cat_features")
            if all([isinstance(c, int) for c in estimator_cat_features]):
                cat_features = [X.columns[idx] for idx in estimator_cat_features]
            elif all([isinstance(c, str) for c in estimator_cat_features]):
                cat_features = estimator_cat_features
            else:
                print(f"WARNING: Unsupported type of cat_features in CatBoost estimator: {estimator_cat_features}")

            del estimator._init_params["cat_features"]

            if cat_features:
                self.logger.info(f"Collected categorical features {cat_features} from user estimator")
                for cat_feature in cat_features:
                    if cat_feature in search_keys:
                        if search_keys[cat_feature] in self._FEATURE_SEARCH_KEY_TYPES:
                            search_keys_for_metrics.append(cat_feature)
                        else:
                            raise ValidationError(self.bundle.get("cat_feature_search_key").format(cat_feature))
        return cat_features, search_keys_for_metrics

    def _collect_search_keys_for_metrics(
        self,
        search_keys: dict[str, SearchKey],
        X: pd.DataFrame,
        search_keys_for_metrics: list[str] | None = None,
    ) -> list[str]:
        result = list(search_keys_for_metrics or [])
        for col, key_type in search_keys.items():
            if key_type in self._FEATURE_SEARCH_KEY_TYPES and col in X.columns and col not in result:
                result.append(col)
        result.extend([c for c in self.id_columns or [] if c not in result])
        return result

    def _get_renamed_baseline_score_column(self, columns_renaming: dict[str, str] | None = None) -> str | None:
        if self.baseline_score_column is None:
            return None
        if columns_renaming:
            return columns_renaming.get(self.baseline_score_column, self.baseline_score_column)
        if self.fit_columns_renaming:
            return self.fit_columns_renaming.get(self.baseline_score_column, self.baseline_score_column)
        return self.baseline_score_column

    def _get_ensemble_score_column(self, fitting_X: pd.DataFrame, fitting_enriched_X: pd.DataFrame) -> str | None:
        renaming = self.fit_columns_renaming or {}
        generated_aliases = self._column_name_aliases(self.fit_generated_features or [], renaming)
        new_external = [
            c for c in fitting_enriched_X.columns if c not in fitting_X.columns and c not in generated_aliases
        ]
        if len(new_external) != 1:
            return None
        column = new_external[0]
        return column if self._is_ensemble_feature(column) else None

    def _drop_rows_missing_score(self, score_column: str, *aligned) -> tuple:
        mask = aligned[0][score_column].notna().to_numpy()
        if mask.all():
            return aligned
        self.logger.info(
            f"Dropping {int((~mask).sum())} rows with NaN in ensemble score '{score_column}' before metrics calculation"
        )
        filtered = []
        for item in aligned:
            if item is None:
                filtered.append(None)
            elif isinstance(item, (pd.DataFrame, pd.Series)):
                filtered.append(item.iloc[mask])
            else:
                filtered.append(np.asarray(item)[mask])
        return tuple(filtered)

    def _has_single_ensemble_score(self) -> bool:
        return self._get_single_ensemble_score_name() is not None

    def _baseline_and_key_feature_aliases(self) -> set[str]:
        renaming = self.fit_columns_renaming or {}
        names: set[str] = set()
        if self.baseline_score_column:
            names |= self._column_name_aliases([self.baseline_score_column], renaming)
        for keys in (self.search_keys, self.fit_search_keys):
            for col, key_type in (keys or {}).items():
                if key_type in self._FEATURE_SEARCH_KEY_TYPES:
                    names |= self._column_name_aliases([col], renaming)
        return names

    def _has_no_important_features(self) -> bool:
        ignorable = self._baseline_and_key_feature_aliases()
        has_real_positive = any(
            name not in ignorable and imp > 0
            for name, imp in zip(self.feature_names_ or [], self.feature_importances_ or [])
        )
        if has_real_positive:
            return False
        if self.baseline_score_column is not None or len(self._ensemble_generated_metadata()) == 1:
            return True
        return len(self.feature_names_ or []) == 0

    def _get_single_ensemble_score_name(self) -> str | None:
        if len(self._ensemble_generated_metadata()) != 1:
            return None
        selected = list(self.feature_names_ or [])
        ensemble = [name for name in selected if self._is_ensemble_feature(name)]
        if len(ensemble) != 1:
            return None
        if any(self._is_extra_enriched_feature(name) for name in selected):
            return None
        return ensemble[0]

    def _is_extra_enriched_feature(self, name: str) -> bool:
        if self._is_ensemble_feature(name):
            return False
        renaming = self.fit_columns_renaming or {}
        aliases = self._column_name_aliases([name], renaming)
        if aliases & set(self.external_source_feature_names or []):
            return True
        if self._search_task is None:
            return False
        for meta in self._search_task.get_all_features_metadata_v2() or []:
            if meta.source == "etalon" or self._is_ensemble_feature(meta.name):
                continue
            if aliases & self._column_name_aliases([meta.name], renaming):
                return True
        return False

    def _reference_rows(self) -> int | None:
        if self.X is None:
            return None
        rows = _num_samples(self.X)
        for eval_pair in self.eval_set or []:
            rows += _num_samples(eval_pair[0])
        return rows

    def _search_key_names(self) -> list[str]:
        return [key.name for key in self.search_keys.values()]

    def _report_sample_names(self) -> list[str]:
        samples = [self.bundle.get("quality_metrics_train_segment")]
        for idx, _ in enumerate(self.eval_set or []):
            samples.append(self.bundle.get("quality_metrics_eval_segment").format(idx + 1))
        return samples

    def _report_dataset_samples(self) -> dict[str, pd.DataFrame]:
        names = self._report_sample_names()
        if self.df_with_original_index is not None:
            return self._report_samples_from_combined(self.df_with_original_index, names, self.fit_search_keys)
        if self.X is None or self.y is None:
            return {}
        date_col = self._get_date_column(self.search_keys)
        frames = {names[0]: self._report_xy_frame(self.X, self.y, date_col)}
        for idx, (eval_x, eval_y) in enumerate(self.eval_set or []):
            if idx + 1 >= len(names):
                break
            frames[names[idx + 1]] = self._report_xy_frame(eval_x, eval_y, date_col)
        return frames

    def _report_samples_from_combined(
        self, df: pd.DataFrame, names: list[str], search_keys: dict[str, SearchKey] | None
    ) -> dict[str, pd.DataFrame]:
        date_col = self._get_date_column(search_keys or {})
        if EVAL_SET_INDEX not in df.columns:
            return {names[0]: self._report_df_frame(df, date_col)} if names else {}
        frames: dict[str, pd.DataFrame] = {}
        for eval_idx in sorted(pd.unique(df[EVAL_SET_INDEX].dropna())):
            name_idx = int(eval_idx)
            if name_idx >= len(names):
                continue
            frames[names[name_idx]] = self._report_df_frame(df[df[EVAL_SET_INDEX] == eval_idx], date_col)
        return frames

    def _report_xy_frame(self, X, y, date_col: str | None) -> pd.DataFrame:
        date = X[date_col] if isinstance(X, pd.DataFrame) and date_col and date_col in X.columns else None
        return make_report_frame(y, date=date)

    def _report_df_frame(self, df: pd.DataFrame, date_col: str | None) -> pd.DataFrame:
        target = df[TARGET] if TARGET in df.columns else pd.Series(np.nan, index=df.index)
        return self._report_xy_frame(df, target, date_col)

    def _report_scored_samples(self) -> dict[str, pd.DataFrame]:
        cached = self._peek_cached_sampled()
        if cached is None:
            return {}
        X_sampled, y_sampled, enriched_X, eval_set_sampled_dict, search_keys, columns_renaming, _generated = cached
        score_col = self._report_score_column(enriched_X)
        if score_col is None:
            return {}
        date_col = self._get_date_column(search_keys or {})
        names = self._report_sample_names()
        frames = {
            names[0]: self._report_scored_frame(X_sampled, y_sampled, enriched_X, score_col, date_col, columns_renaming)
        }
        for idx, (eval_X, enriched_eval_X, eval_y) in eval_set_sampled_dict.items():
            name_idx = idx + 1
            if name_idx >= len(names):
                continue
            frames[names[name_idx]] = self._report_scored_frame(
                eval_X, eval_y, enriched_eval_X, score_col, date_col, columns_renaming
            )
        return frames

    def _report_scored_frame(
        self,
        X: pd.DataFrame,
        y,
        enriched: pd.DataFrame,
        score_col: str,
        date_col: str | None,
        columns_renaming: dict[str, str] | None,
    ) -> pd.DataFrame:
        target = y
        if target is None and TARGET in enriched.columns:
            target = enriched[TARGET]
        date_name = self._report_existing_column(date_col, columns_renaming, X, enriched)
        baseline_name = self._report_existing_column(self.baseline_score_column, columns_renaming, X, enriched)
        return make_report_frame(
            target,
            date=self._report_column_values(date_name, X, enriched),
            score=enriched[score_col] if score_col in enriched.columns else None,
            baseline=self._report_column_values(baseline_name, X, enriched),
        )

    def _report_score_column(self, enriched_X: pd.DataFrame) -> str | None:
        name = self._get_single_ensemble_score_name()
        if name and name in enriched_X.columns:
            return name
        return None

    def _report_existing_column(
        self, name: str | None, renaming: dict[str, str] | None, *frames: pd.DataFrame
    ) -> str | None:
        if not name:
            return None
        aliases = self._column_name_aliases([name], renaming or {})
        for frame in frames:
            if not isinstance(frame, pd.DataFrame):
                continue
            for col in frame.columns:
                if col in aliases:
                    return col
        return None

    @staticmethod
    def _report_column_values(column: str | None, *frames: pd.DataFrame):
        if not column:
            return None
        for frame in frames:
            if isinstance(frame, pd.DataFrame) and column in frame.columns:
                return frame[column]
        return None

    def _peek_cached_sampled(self):
        if not self.__cached_sampled_datasets:
            return None
        return max(self.__cached_sampled_datasets.values(), key=lambda item: len(item[0]) if item[0] is not None else 0)

    def _assemble_report_data(self):
        features, sources, model_shap, summary, autofe, feature_monthly_psi, feature_monthly_auc = (
            self._report_search_results()
        )
        search_id = self._report_search_id()
        return assemble_report_data(
            search_id=search_id,
            search_keys=self._search_key_names(),
            search_duration_seconds=self.search_duration_seconds,
            reference_rows=self._reference_rows(),
            samples=self._report_sample_names(),
            metrics_df=self.metrics_raw if self.metrics_raw is not None else self.metrics,
            metric_name=self.metrics_metric_name,
            model_features=summary.model_features,
            is_binary=self.model_task_type == ModelTaskType.BINARY,
            dataset_samples=self._report_dataset_samples(),
            scored_samples=self._report_scored_samples(),
            bundle=self.bundle,
            summary=summary,
            features=features,
            sources=sources,
            autofe=autofe,
            model_feature_shap=model_shap,
            feature_monthly_psi=feature_monthly_psi,
            feature_monthly_auc=feature_monthly_auc,
        )

    def _report_search_results(self):
        features_meta = []
        if self._search_task is not None:
            features_meta = list(self._search_task.get_all_features_metadata_v2() or [])
        features, sources, model_shap, summary, feature_monthly_psi, feature_monthly_auc = build_search_results(
            features_meta=features_meta,
            is_ensemble=self._is_ensemble_feature,
            generated_names=self._column_name_aliases(
                self.fit_generated_features or [], self.fit_columns_renaming or {}
            ),
            generated_features=self._search_task.get_all_generated_features() if self._search_task else [],
            joined_ads_features_count=(
                self._search_task.get_joined_ads_features_count() if self._search_task else None
            ),
            joined_ads_count=self._search_task.get_joined_ads_count() if self._search_task else None,
        )
        autofe = autofe_rows_from_description(
            self.get_autofe_features_description(features_meta=features_meta),
            self.bundle,
        )
        return features, sources, model_shap, summary, autofe, feature_monthly_psi, feature_monthly_auc

    def _score_report_html(self) -> str | None:
        if self._search_task is None or not self._has_single_ensemble_score():
            return None
        report_data = self._assemble_report_data()
        self.report_html = generate_html_report(report_data)
        return self.report_html

    def _is_ensemble_feature(self, column_name: str) -> bool:
        renaming = self.fit_columns_renaming or {}
        aliases = self._column_name_aliases([column_name], renaming)
        ensemble_names = self._ensemble_feature_names_from_metadata()
        if not ensemble_names:
            return False
        return bool(aliases & self._column_name_aliases(list(ensemble_names), renaming))

    @staticmethod
    def _match_autofe_meta_by_names(
        names: set[str],
        features_meta: list[FeaturesMetadataV2],
        used_names: set[str],
    ) -> FeaturesMetadataV2 | None:
        available = [meta for meta in features_meta or [] if meta.name not in used_names]
        by_name = {meta.name: meta for meta in available}
        for name in names:
            matched = by_name.get(name)
            if matched is not None:
                return matched
        return None

    def _add_autofe_description(
        self,
        descriptions: list[dict],
        used_names: set[str],
        feature_meta: FeaturesMetadataV2 | None,
        source_names: list[str],
        operand_names: Iterable[str],
    ) -> None:
        if feature_meta is None or not feature_meta.shap_value:
            return
        description: dict = {}
        description["shap"] = feature_meta.shap_value
        source = feature_meta.data_source or ""
        description[self.bundle.get("autofe_descriptions_sources")] = source.replace(
            "AutoFE: features from ", ""
        ).replace("AutoFE: feature from ", "")
        description[self.bundle.get("autofe_descriptions_feature_name")] = feature_meta.name
        feature_idx = 1
        for hashed in source_names:
            description[self.bundle.get("autofe_descriptions_feature").format(feature_idx)] = hashed
            feature_idx += 1
        # Don't show features with more than 2 base columns
        if feature_idx > 3:
            return
        description[self.bundle.get("autofe_descriptions_function")] = ",".join(sorted(operand_names))
        used_names.add(feature_meta.name)
        descriptions.append(description)

    def _ensemble_generated_metadata(self):
        autofe_meta = self._search_task.get_autofe_metadata() if self._search_task else None
        if not autofe_meta:
            return []
        matched = []
        for meta in autofe_meta:
            feature = _parse_generated_feature(meta)
            if feature is not None and isinstance(feature.op, EnsembleModel):
                matched.append((meta, feature.op))
        return matched

    def _ensemble_feature_names_from_metadata(self) -> set[str]:
        names: set[str] = set()
        for meta, op in self._ensemble_generated_metadata():
            feature = (
                Feature(op, [])
                .set_display_index(meta.display_index)
                .set_alias(meta.alias)
                .set_op_params(meta.operator_params or {})
            )
            names.add(feature.get_display_name(shorten=True, unhash=True))
            if meta.alias:
                names.add(meta.alias)
        return names

    def _psi_exceeds_threshold(self, psi: float | None, threshold: float) -> bool:
        return psi is not None and not pd.isna(psi) and psi > threshold

    def _psi_stability_keepers(self) -> set[str]:
        """Features that stay in the report even when PSI is above the stability threshold."""
        renaming = self.fit_columns_renaming or {}
        keepers: set[str] = set()
        if self.baseline_score_column:
            keepers |= self._column_name_aliases([self.baseline_score_column], renaming)
        if self.fit_select_features:
            return keepers
        return keepers | self._column_name_aliases(self._get_original_client_columns(), renaming)

    def _get_original_client_columns(self) -> set[str]:
        renaming = self.fit_columns_renaming or {}
        generated = self._column_name_aliases(self.fit_generated_features or [], renaming)
        join_only_keys = self._join_only_search_key_columns()
        if isinstance(self.X, pd.DataFrame):
            return {
                c
                for c in self.X.columns
                if c not in generated and c not in join_only_keys and c not in (TARGET, EVAL_SET_INDEX, DEFAULT_INDEX)
            }
        if self.X is not None:
            return {str(i) for i in range(np.shape(self.X)[1])}
        return set()

    def _join_only_search_key_columns(self) -> set[str]:
        """Search keys that are not model features (phone, date, IP, email, and their hashed aliases)."""
        renaming = self.fit_columns_renaming or {}
        names: set[str] = set()
        for col, key_type in self._get_fit_search_keys_with_original_names().items():
            if key_type not in self._FEATURE_SEARCH_KEY_TYPES:
                names |= self._column_name_aliases([col], renaming)
        for col, key_type in (self.fit_search_keys or {}).items():
            if key_type not in self._FEATURE_SEARCH_KEY_TYPES:
                names |= self._column_name_aliases([col], renaming)
        return names

    def _should_show_client_feature_in_report(self, is_client_feature: bool, column_name: str) -> bool:
        return (
            is_client_feature
            and not self.fit_select_features
            and column_name not in self._join_only_search_key_columns()
        )

    def _get_cat_features_for_psi(
        self,
        client_cat_features: list[str] | None,
        cat_features_from_backend: list[str],
        search_keys: dict[str, SearchKey],
        columns_renaming: dict[str, str] | None,
    ) -> list[str]:
        def to_renamed(name: str) -> str:
            if columns_renaming:
                return columns_renaming.get(name, name)
            if self.fit_columns_renaming:
                return self.fit_columns_renaming.get(name, name)
            return name

        cat_features = {
            to_renamed(c) for c in (client_cat_features or []) + cat_features_from_backend + list(search_keys.keys())
        }
        date_column = self._get_date_column(search_keys)
        if date_column:
            cat_features.discard(to_renamed(date_column))
        return sorted(cat_features)

    def _resolve_client_features_in_sampled(
        self,
        client_features: list[str],
        columns_renaming: dict[str, str],
        available_columns: Iterable[str],
    ) -> tuple[list[str], set[str]]:
        available_columns_set = set(available_columns)
        resolved: list[str] = []
        seen: set[str] = set()

        def add_column(column: str) -> None:
            if column in available_columns_set and column not in seen:
                resolved.append(column)
                seen.add(column)

        for feature in client_features:
            renamed = columns_renaming.get(feature, feature)
            if renamed in available_columns_set:
                add_column(renamed)
                continue

            one_hot_group = None
            if self.add_info is not None and self.add_info.true_one_hot_groups:
                one_hot_group = self.add_info.true_one_hot_groups.get(feature)
                if one_hot_group is None:
                    one_hot_group = self.add_info.true_one_hot_groups.get(renamed)
            if one_hot_group:
                for one_hot_feature in one_hot_group:
                    add_column(columns_renaming.get(one_hot_feature, one_hot_feature))
                continue

            if self.add_info is not None and self.add_info.pseudo_one_hot_groups:
                pseudo_one_hot_group = self.add_info.pseudo_one_hot_groups.get(feature)
                if pseudo_one_hot_group is None:
                    pseudo_one_hot_group = self.add_info.pseudo_one_hot_groups.get(renamed)
                if pseudo_one_hot_group:
                    for one_hot_feature in pseudo_one_hot_group:
                        add_column(columns_renaming.get(one_hot_feature, one_hot_feature))

        missing = {columns_renaming.get(feature, feature) for feature in client_features} - seen
        return resolved, missing

    def _get_etalon_columns_renamed(
        self,
        columns_renaming: dict[str, str],
        available_columns: Iterable[str],
    ) -> list[str]:
        available = list(available_columns)
        if self.df_with_original_index is not None:
            etalon_columns = [c for c in self.df_with_original_index.columns if c not in [EVAL_SET_INDEX, TARGET]]
        else:
            # Restored-from-search_id enrichers have no df_with_original_index; use sampled X columns.
            etalon_columns = [c for c in available if c not in [EVAL_SET_INDEX, TARGET]]
        resolved, _ = self._resolve_client_features_in_sampled(etalon_columns, columns_renaming, available)
        return resolved

    @staticmethod
    def _column_name_aliases(
        names: list[str] | set[str] | tuple[str, ...], columns_renaming: dict[str, str]
    ) -> set[str]:
        """Return names in both hashed and original forms for exclusion matching."""
        hashed_to_original = dict(columns_renaming)
        original_to_hashed = {original: hashed for hashed, original in columns_renaming.items()}
        aliases: set[str] = set()
        for name in names:
            aliases.add(name)
            aliases.add(hashed_to_original.get(name, name))
            aliases.add(original_to_hashed.get(name, name))
        return aliases

    @staticmethod
    def _columns_to_exclude(
        exclude_features_sources: list[str] | None = None,
        exclude_features: list[str] | None = None,
    ) -> list[str]:
        return sorted(list(set(exclude_features_sources or []) | set(exclude_features or [])))

    def _get_cached_enriched_data(
        self,
        X: pd.DataFrame | pd.Series | np.ndarray | None = None,
        y: pd.DataFrame | pd.Series | np.ndarray | list | None = None,
        eval_set: list[tuple] | tuple | None = None,
        exclude_features_sources: list[str] | None = None,
        exclude_features: list[str] | None = None,
        remove_outliers_calc_metrics: bool | None = None,
        cv_override: BaseCrossValidator | CVType | str | None = None,
        search_keys_for_metrics: list[str] | None = None,
        progress_bar: ProgressBar | None = None,
        progress_callback: Callable[[SearchProgress], Any] | None = None,
        client_cat_features: list[str] | None = None,
        exclude_oot: bool = False,
    ):
        is_input_same_as_fit, X, y, eval_set = self._is_input_same_as_fit(X, y, eval_set)
        is_demo_dataset = hash_input(X, y, eval_set) in DEMO_DATASET_HASHES
        checked_eval_set = self._check_eval_set(eval_set, X)
        validated_X, validated_y, validated_eval_set = self._validate_train_eval(X, y, checked_eval_set)

        sampled_data = self._get_enriched_datasets(
            validated_X=validated_X,
            validated_y=validated_y,
            validated_eval_set=validated_eval_set,
            exclude_features_sources=exclude_features_sources,
            exclude_features=exclude_features,
            is_input_same_as_fit=is_input_same_as_fit,
            is_demo_dataset=is_demo_dataset,
            remove_outliers_calc_metrics=remove_outliers_calc_metrics,
            progress_bar=progress_bar,
            progress_callback=progress_callback,
            exclude_oot=exclude_oot,
        )
        X_sampled, y_sampled, enriched_X, eval_set_sampled_dict, search_keys, columns_renaming, generated_features = (
            dataclasses.astuple(sampled_data)
        )

        excluding_search_keys = list(search_keys.keys())
        if search_keys_for_metrics is not None and len(search_keys_for_metrics) > 0:
            should_not_exclude = set()
            for sk in excluding_search_keys:
                renamed_sk = columns_renaming.get(sk, sk)
                if renamed_sk in search_keys_for_metrics or renamed_sk in self.feature_names_:
                    should_not_exclude.add(sk)
            excluding_search_keys = [sk for sk in excluding_search_keys if sk not in should_not_exclude]

        self.logger.info(f"Excluding search keys: {excluding_search_keys}")

        file_meta = self._search_task.get_file_metadata(self._get_trace_id())
        fit_dropped_features = list(self.fit_dropped_features or file_meta.droppedColumns or [])
        renamed_to_original = dict(columns_renaming)

        # Exclude search keys / system cols in both hashed and original name forms.
        excluded_client_columns = self._column_name_aliases(
            list(excluding_search_keys)
            + fit_dropped_features
            + [DateTimeConverter.DATETIME_COL, SYSTEM_RECORD_ID, ENTITY_SYSTEM_RECORD_ID],
            columns_renaming,
        )
        # Baseline should not use search-key-derived generated features (e.g. datetime cyclical).
        excluded_baseline_columns = excluded_client_columns | self._column_name_aliases(
            generated_features, columns_renaming
        )

        # Client columns for enriched metrics (respects select_features).
        client_features = [
            c
            for c in validated_X.columns.to_list()
            if (not self.fit_select_features or c in set(self.feature_names_).union(self.id_columns or []))
            and c not in excluded_client_columns
        ]
        for f in generated_features:
            original_f = renamed_to_original.get(f, f)
            if original_f in self.feature_names_ and original_f not in client_features:
                client_features.append(original_f)
        if self.baseline_score_column is not None and self.baseline_score_column not in client_features:
            client_features.append(self.baseline_score_column)
        self.logger.info(f"Client features column on prepare data for metrics: {client_features}")

        selected_enriched_features = [c for c in self.feature_names_ if c not in client_features]

        X_sorted, y_sorted = self._sort_by_system_record_id(X_sampled, y_sampled, self.cv)
        enriched_X_sorted, enriched_y_sorted = self._sort_by_system_record_id(enriched_X, y_sampled, self.cv)

        cv, groups = self._get_cv_and_groups(enriched_X_sorted, cv_override, search_keys)

        existing_selected_enriched_features = [
            columns_renaming.get(c, c)
            for c in selected_enriched_features
            if columns_renaming.get(c, c) in enriched_X_sorted.columns
        ]

        etalon_columns_in_sampled = self._get_etalon_columns_renamed(columns_renaming, X_sorted.columns)
        # Baseline: all etalon columns except search keys and generated (cyclical) features.
        baseline_client_features_in_sampled = [
            c for c in etalon_columns_in_sampled if c not in excluded_baseline_columns
        ]
        self.logger.info(f"Baseline etalon columns for metrics: {baseline_client_features_in_sampled}")
        if self.fit_select_features:
            enriched_client_features_in_sampled, missing_client_features = self._resolve_client_features_in_sampled(
                client_features, columns_renaming, X_sorted.columns
            )
        else:
            # Enriched may still use generated features; baseline does not.
            enriched_client_features_in_sampled = [
                c for c in etalon_columns_in_sampled if c not in excluded_client_columns
            ]
            missing_client_features = set()
        if missing_client_features:
            self.logger.warning(
                "Client features missing from sampled data and excluded from enriched metrics: "
                f"{sorted(missing_client_features)}"
            )

        fitting_X = X_sorted[baseline_client_features_in_sampled].copy()
        enriched_columns_for_fitting = []
        seen_enriched_columns: set[str] = set()
        for column in enriched_client_features_in_sampled + existing_selected_enriched_features:
            if column not in seen_enriched_columns:
                enriched_columns_for_fitting.append(column)
                seen_enriched_columns.add(column)
        fitting_enriched_X = enriched_X_sorted[enriched_columns_for_fitting].copy()

        renamed_generate_features = [columns_renaming.get(c, c) for c in (self.generate_features or [])]
        renamed_client_cat_features = [columns_renaming.get(c, c) for c in (client_cat_features or [])]

        # Detect and drop high cardinality columns in train
        columns_with_high_cardinality = FeaturesValidator.find_high_cardinality(fitting_X)
        non_excluding_columns = renamed_generate_features + renamed_client_cat_features
        columns_with_high_cardinality = [c for c in columns_with_high_cardinality if c not in non_excluding_columns]
        if len(columns_with_high_cardinality) > 0:
            self.logger.warning(
                f"High cardinality columns {columns_with_high_cardinality} will be dropped for metrics calculation"
            )
            fitting_X = fitting_X.drop(columns=columns_with_high_cardinality, errors="ignore")
            fitting_enriched_X = fitting_enriched_X.drop(columns=columns_with_high_cardinality, errors="ignore")

        # Detect and drop constant columns
        constant_columns = [
            c
            for c in FeaturesValidator.find_constant_features(fitting_X)
            if self.fit_columns_renaming.get(c, c) not in (self.id_columns or [])
        ]
        if len(constant_columns) > 0:
            self.logger.warning(f"Constant columns {constant_columns} will be dropped for metrics calculation")
            fitting_X = fitting_X.drop(columns=constant_columns, errors="ignore")
            fitting_enriched_X = fitting_enriched_X.drop(columns=constant_columns, errors="ignore")

        # TODO maybe there is no more need for these convertions
        # Remove datetime features
        datetime_features = [
            f
            for f in fitting_X.columns
            if is_datetime64_any_dtype(fitting_X[f]) or isinstance(fitting_X[f].dtype, pd.PeriodDtype)
        ]
        if len(datetime_features) > 0:
            self.logger.warning(self.bundle.get("dataset_date_features").format(datetime_features))
            fitting_X = fitting_X.drop(columns=datetime_features, errors="ignore")
            fitting_enriched_X = fitting_enriched_X.drop(columns=datetime_features, errors="ignore")

        bool_columns = []
        for col in fitting_X.columns:
            if is_bool(fitting_X[col]):
                bool_columns.append(col)
                fitting_X[col] = fitting_X[col].astype(str)
                fitting_enriched_X[col] = fitting_enriched_X[col].astype(str)
        if len(bool_columns) > 0:
            self.logger.warning(f"Bool columns {bool_columns} was converted to string for metrics calculation")

        decimal_columns_to_fix = find_numbers_with_decimal_comma(fitting_X)
        if len(decimal_columns_to_fix) > 0:
            self.logger.warning(f"Convert strings with decimal comma to float: {decimal_columns_to_fix}")
            for col in decimal_columns_to_fix:
                fitting_X[col] = fitting_X[col].astype("string").str.replace(",", ".", regex=False).astype(np.float64)
                fitting_enriched_X[col] = (
                    fitting_enriched_X[col].astype("string").str.replace(",", ".", regex=False).astype(np.float64)
                )

        fitting_eval_set_dict = {}
        fitting_x_columns = fitting_X.columns.to_list()
        # Idempotently sort columns
        fitting_x_columns = sort_columns(
            fitting_X, y_sorted, search_keys, self.model_task_type, sort_all_columns=True, logger=self.logger
        )
        fitting_X = fitting_X[fitting_x_columns]
        fitting_X, _ = self._encode_id_columns(fitting_X)
        self.logger.info(f"Final sorted list of fitting X columns: {fitting_x_columns}")
        fitting_enriched_x_columns = fitting_enriched_X.columns.to_list()
        fitting_enriched_x_columns = sort_columns(
            fitting_enriched_X,
            enriched_y_sorted,
            search_keys,
            self.model_task_type,
            sort_all_columns=True,
            logger=self.logger,
        )
        fitting_enriched_X = fitting_enriched_X[fitting_enriched_x_columns]
        fitting_enriched_X, _ = self._encode_id_columns(fitting_enriched_X)
        self.logger.info(f"Final sorted list of fitting enriched X columns: {fitting_enriched_x_columns}")
        date_column = self._get_date_column(search_keys)
        eval_set_dates = {}
        for idx, eval_tuple in eval_set_sampled_dict.items():
            eval_X_sampled, enriched_eval_X, eval_y_sampled = eval_tuple
            eval_X_sorted, eval_y_sorted = self._sort_by_system_record_id(eval_X_sampled, eval_y_sampled, self.cv)
            enriched_eval_X_sorted, enriched_eval_y_sorted = self._sort_by_system_record_id(
                enriched_eval_X, eval_y_sampled, self.cv
            )
            if date_column is not None and date_column in eval_X_sorted.columns:
                eval_set_dates[idx] = eval_X_sorted[date_column]
            fitting_eval_X = eval_X_sorted[fitting_x_columns].copy()
            fitting_enriched_eval_X = enriched_eval_X_sorted[fitting_enriched_x_columns].copy()

            # Convert bool to string in eval_set
            if len(bool_columns) > 0:
                for col in bool_columns:
                    fitting_eval_X[col] = fitting_eval_X[col].astype(str)
                    fitting_enriched_eval_X[col] = fitting_enriched_eval_X[col].astype(str)

            # Correct string features with decimal commas
            if len(decimal_columns_to_fix) > 0:
                for col in decimal_columns_to_fix:
                    fitting_eval_X[col] = (
                        fitting_eval_X[col].astype("string").str.replace(",", ".", regex=False).astype(np.float64)
                    )
                    fitting_enriched_eval_X[col] = (
                        fitting_enriched_eval_X[col]
                        .astype("string")
                        .str.replace(",", ".", regex=False)
                        .astype(np.float64)
                    )

            fitting_eval_X, unknown_dict = self._encode_id_columns(fitting_eval_X)
            fitting_enriched_eval_X, _ = self._encode_id_columns(fitting_enriched_eval_X)

            if len(unknown_dict) > 0:
                print(self.bundle.get("unknown_id_column_value_in_eval_set").format(unknown_dict))

            fitting_eval_set_dict[idx] = (
                fitting_eval_X,
                eval_y_sorted,
                fitting_enriched_eval_X,
                enriched_eval_y_sorted,
            )

        date_X_sorted = X_sorted[date_column].copy() if date_column is not None and date_column in X_sorted.columns else None

        return (
            validated_X,
            fitting_X,
            y_sorted,
            fitting_enriched_X,
            enriched_y_sorted,
            fitting_eval_set_dict,
            search_keys,
            groups,
            cv,
            columns_renaming,
            eval_set_dates,
            date_X_sorted,
        )

    @dataclass
    class _EnrichedDataForMetrics:
        X_sampled: pd.DataFrame
        y_sampled: pd.Series
        enriched_X: pd.DataFrame
        eval_set_sampled_dict: dict[int, tuple[pd.DataFrame, pd.Series]]
        search_keys: dict[str, SearchKey]
        columns_renaming: dict[str, str]
        generated_features: list[str]

    @dataclass(frozen=True)
    class _MetricsCacheOptions:
        outliers_removed: bool
        exclude_features_sources: tuple[str, ...]
        exclude_features: tuple[str, ...]
        exclude_oot: bool

    def _effective_remove_outliers_for_metrics(self, remove_outliers_calc_metrics: bool | None) -> bool:
        if self.model_task_type != ModelTaskType.REGRESSION:
            return False
        return True if remove_outliers_calc_metrics is None else bool(remove_outliers_calc_metrics)

    def _metrics_cache_options(
        self,
        remove_outliers_calc_metrics: bool | None = None,
        exclude_features_sources: list[str] | None = None,
        exclude_oot: bool = False,
        exclude_features: list[str] | None = None,
    ) -> _MetricsCacheOptions:
        return self._MetricsCacheOptions(
            outliers_removed=self._effective_remove_outliers_for_metrics(remove_outliers_calc_metrics),
            exclude_features_sources=tuple(sorted(exclude_features_sources or [])),
            exclude_features=tuple(sorted(exclude_features or [])),
            exclude_oot=bool(exclude_oot),
        )

    def _metrics_cache_key(
        self,
        validated_X: pd.DataFrame | pd.Series | np.ndarray | None,
        validated_y: pd.DataFrame | pd.Series | np.ndarray | list | None,
        validated_eval_set: list[tuple] | None,
        opts: _MetricsCacheOptions,
    ) -> str:
        base = hash_input(validated_X, validated_y, validated_eval_set)
        exclude_sources_key = ",".join(opts.exclude_features_sources)
        exclude_features_key = ",".join(opts.exclude_features)
        return (
            f"{base}|outliers_removed={opts.outliers_removed}"
            f"|exclude={exclude_sources_key}|exclude_features={exclude_features_key}|exclude_oot={opts.exclude_oot}"
        )

    def _get_metrics_cache_key(
        self,
        validated_X: pd.DataFrame | pd.Series | np.ndarray | None,
        validated_y: pd.DataFrame | pd.Series | np.ndarray | list | None,
        validated_eval_set: list[tuple] | None,
        remove_outliers_calc_metrics: bool | None = None,
        exclude_features_sources: list[str] | None = None,
        exclude_oot: bool = False,
        exclude_features: list[str] | None = None,
    ) -> str:
        """Cache key for enriched metrics datasets (convenience wrapper for tests/callers)."""
        return self._metrics_cache_key(
            validated_X,
            validated_y,
            validated_eval_set,
            self._metrics_cache_options(
                remove_outliers_calc_metrics, exclude_features_sources, exclude_oot, exclude_features
            ),
        )

    def __try_reuse_metrics_cache(
        self,
        validated_X: pd.DataFrame | pd.Series | np.ndarray | None,
        validated_y: pd.DataFrame | pd.Series | np.ndarray | list | None,
        validated_eval_set: list[tuple] | None,
        wanted: _MetricsCacheOptions,
        is_input_same_as_fit: bool,
    ) -> _EnrichedDataForMetrics | None:
        if not is_input_same_as_fit:
            return None

        wanted_hash = self._metrics_cache_key(validated_X, validated_y, validated_eval_set, wanted)
        if wanted_hash in self.__cached_sampled_datasets:
            self.logger.info("Cached enriched dataset found - use it")
            return self.__get_sampled_cached_enriched(wanted_hash)

        # Prefer single-dimension siblings, then the maximally full entry (PSI-style).
        candidates: list[FeaturesEnricher._MetricsCacheOptions] = []
        if wanted.exclude_features_sources:
            candidates.append(dataclasses.replace(wanted, exclude_features_sources=()))
        if wanted.exclude_features:
            candidates.append(dataclasses.replace(wanted, exclude_features=()))
        if wanted.outliers_removed:
            candidates.append(dataclasses.replace(wanted, outliers_removed=False))
        if wanted.exclude_oot:
            candidates.append(dataclasses.replace(wanted, exclude_oot=False))
        fullest = self._MetricsCacheOptions(
            outliers_removed=False,
            exclude_features_sources=(),
            exclude_features=(),
            exclude_oot=False,
        )
        if fullest != wanted and fullest not in candidates:
            candidates.append(fullest)

        for source in candidates:
            if not self._can_derive_metrics_cache(source, wanted):
                continue
            source_hash = self._metrics_cache_key(validated_X, validated_y, validated_eval_set, source)
            if source_hash not in self.__cached_sampled_datasets:
                continue

            drop_ids: set | None = None
            if wanted.outliers_removed and not source.outliers_removed:
                enriched_peek = self.__cached_sampled_datasets[source_hash][2]
                rows_to_drop = self.__resolve_target_outlier_rows()
                drop_ids = set(rows_to_drop[ENTITY_SYSTEM_RECORD_ID]) if rows_to_drop is not None else set()
                if drop_ids and ENTITY_SYSTEM_RECORD_ID not in enriched_peek.columns:
                    continue

            sources_to_drop = [f for f in wanted.exclude_features_sources if f not in source.exclude_features_sources]
            features_to_drop = [f for f in wanted.exclude_features if f not in source.exclude_features]
            self.logger.info(f"Cached fuller dataset found ({source}) - derive wanted view ({wanted})")
            return self.__get_sampled_cached_enriched(
                source_hash,
                exclude_features_sources=sources_to_drop or None,
                write_hash=wanted_hash,
                drop_entity_ids=drop_ids,
                drop_oot_evals=wanted.exclude_oot and not source.exclude_oot,
                exclude_features=features_to_drop or None,
            )

        return None

    @staticmethod
    def _can_derive_metrics_cache(source: _MetricsCacheOptions, wanted: _MetricsCacheOptions) -> bool:
        """True if wanted can be derived from source by only dropping columns/rows/OOT evals."""
        if source == wanted:
            return True
        if source.outliers_removed and not wanted.outliers_removed:
            return False
        if source.exclude_oot and not wanted.exclude_oot:
            return False
        if not set(source.exclude_features_sources).issubset(wanted.exclude_features_sources):
            return False
        if not set(source.exclude_features).issubset(wanted.exclude_features):
            return False
        return True

    def _get_enriched_datasets(
        self,
        validated_X: pd.DataFrame | pd.Series | np.ndarray | None,
        validated_y: pd.DataFrame | pd.Series | np.ndarray | list | None,
        validated_eval_set: list[tuple] | None,
        exclude_features_sources: list[str] | None,
        is_input_same_as_fit: bool,
        is_demo_dataset: bool,
        remove_outliers_calc_metrics: bool | None,
        progress_bar: ProgressBar | None,
        progress_callback: Callable[[SearchProgress], Any] | None,
        exclude_oot: bool = False,
        exclude_features: list[str] | None = None,
    ) -> _EnrichedDataForMetrics:
        wanted = self._metrics_cache_options(
            remove_outliers_calc_metrics, exclude_features_sources, exclude_oot, exclude_features
        )
        reused = self.__try_reuse_metrics_cache(
            validated_X, validated_y, validated_eval_set, wanted, is_input_same_as_fit
        )
        if reused is not None:
            return reused

        # as-input / from-fit keep OOT when present
        write_opts = dataclasses.replace(wanted, exclude_oot=False)
        write_hash = self._metrics_cache_key(validated_X, validated_y, validated_eval_set, write_opts)

        if len(self.feature_names_) == 0 or all([f in validated_X.columns for f in self.feature_names_]):
            self.logger.info("No external features selected. So use only input datasets for metrics calculation")
            return self.__get_enriched_as_input(
                validated_X, validated_y, validated_eval_set, is_demo_dataset, write_hash
            )
        # TODO save and check if dataset was deduplicated - use imbalance branch for such case
        elif (
            not exclude_features_sources
            and not exclude_features
            and is_input_same_as_fit
            and self.df_with_original_index is not None
        ):
            self.logger.info("Dataset is not imbalanced, so use enriched_X from fit")
            return self.__get_enriched_from_fit(
                validated_X, validated_y, validated_eval_set, remove_outliers_calc_metrics, write_hash
            )
        else:
            self.logger.info(
                "Dataset is imbalanced or features are excluded or X was passed or this is saved search. Run transform"
            )
            print(self.bundle.get("prepare_data_for_metrics"))
            # Transform payload matches exclude_oot → write under wanted key
            write_hash = self._metrics_cache_key(validated_X, validated_y, validated_eval_set, wanted)
            return self.__get_enriched_from_transform(
                validated_X,
                validated_y,
                validated_eval_set,
                exclude_features_sources,
                progress_bar,
                progress_callback,
                exclude_oot=exclude_oot,
                datasets_hash=write_hash,
                exclude_features=exclude_features,
            )

    def __resolve_target_outlier_rows(self) -> pd.DataFrame | None:
        """Return fit rows matching target outliers, or None. Prints the standard warning when dropping."""
        if self._search_task is None or self.df_with_original_index is None:
            return None
        target_outliers_df = self._search_task.get_target_outliers(self._get_trace_id())
        if target_outliers_df is None or len(target_outliers_df) == 0:
            return None
        outliers = pd.merge(
            self.df_with_original_index,
            target_outliers_df,
            on=ENTITY_SYSTEM_RECORD_ID,
            how="inner",
        )
        if len(outliers) == 0:
            return None
        top_outliers = outliers.sort_values(by=TARGET, ascending=False)[TARGET].head(3)
        msg = self.bundle.get("target_outliers_warning").format(len(target_outliers_df), top_outliers, "")
        print(msg)
        self.logger.warning(msg)
        return outliers

    def __get_sampled_cached_enriched(
        self,
        datasets_hash: str,
        exclude_features_sources: list[str] | None = None,
        write_hash: str | None = None,
        drop_entity_ids: set | None = None,
        drop_oot_evals: bool = False,
        exclude_features: list[str] | None = None,
    ) -> _EnrichedDataForMetrics:
        X_sampled, y_sampled, enriched_X, eval_set_sampled_dict, search_keys, columns_renaming, generated_features = (
            self.__cached_sampled_datasets[datasets_hash]
        )
        columns_to_exclude = self._columns_to_exclude(exclude_features_sources, exclude_features)
        if columns_to_exclude:
            enriched_X = enriched_X.drop(columns=columns_to_exclude, errors="ignore")
            # Keep eval enriched frames consistent with train exclusions.
            updated_eval_set = {}
            for idx, (eval_X_sampled, enriched_eval_X, eval_y_sampled) in eval_set_sampled_dict.items():
                updated_eval_set[idx] = (
                    eval_X_sampled,
                    enriched_eval_X.drop(columns=columns_to_exclude, errors="ignore"),
                    eval_y_sampled,
                )
            eval_set_sampled_dict = updated_eval_set

        if drop_entity_ids:
            enriched_X = enriched_X.loc[~enriched_X[ENTITY_SYSTEM_RECORD_ID].isin(drop_entity_ids)].copy()
            X_sampled = X_sampled.loc[X_sampled.index.isin(enriched_X.index)].copy()
            y_sampled = y_sampled.loc[y_sampled.index.isin(enriched_X.index)].copy()
            updated_eval_set = {}
            for idx, (eval_X_sampled, enriched_eval_X, eval_y_sampled) in eval_set_sampled_dict.items():
                if ENTITY_SYSTEM_RECORD_ID in enriched_eval_X.columns:
                    enriched_eval_X = enriched_eval_X.loc[
                        ~enriched_eval_X[ENTITY_SYSTEM_RECORD_ID].isin(drop_entity_ids)
                    ].copy()
                eval_X_sampled = eval_X_sampled.loc[eval_X_sampled.index.isin(enriched_eval_X.index)].copy()
                eval_y_sampled = eval_y_sampled.loc[eval_y_sampled.index.isin(enriched_eval_X.index)].copy()
                updated_eval_set[idx] = (eval_X_sampled, enriched_eval_X, eval_y_sampled)
            eval_set_sampled_dict = updated_eval_set

        if drop_oot_evals:
            eval_set_sampled_dict = {
                idx: (eval_X_sampled, enriched_eval_X, eval_y_sampled)
                for idx, (eval_X_sampled, enriched_eval_X, eval_y_sampled) in eval_set_sampled_dict.items()
                if eval_y_sampled is not None and not eval_y_sampled.isna().all()
            }

        cache_hash = write_hash or datasets_hash
        # Never overwrite a fuller cache entry with an excluded view of the same key.
        if cache_hash == datasets_hash and columns_to_exclude:
            return self.__mk_sampled_data_tuple(
                X_sampled,
                y_sampled,
                enriched_X,
                eval_set_sampled_dict,
                search_keys,
                columns_renaming,
                generated_features,
            )

        return self.__cache_and_return_results(
            cache_hash,
            X_sampled,
            y_sampled,
            enriched_X,
            eval_set_sampled_dict,
            columns_renaming,
            search_keys,
            generated_features,
        )

    def __get_enriched_as_input(
        self,
        validated_X: pd.DataFrame,
        validated_y: pd.Series,
        eval_set: list[tuple] | None,
        is_demo_dataset: bool,
        datasets_hash: str,
    ) -> _EnrichedDataForMetrics:
        eval_set_sampled_dict = {}

        df = validated_X.copy()
        df[TARGET] = validated_y

        if eval_set is not None:
            df[EVAL_SET_INDEX] = 0
            for idx, (eval_x, eval_y) in enumerate(eval_set):
                eval_xy = eval_x.copy()
                eval_xy[TARGET] = eval_y
                eval_xy[EVAL_SET_INDEX] = idx + 1
                df = pd.concat([df, eval_xy])

        search_keys = self.search_keys.copy()
        search_keys = self.__prepare_search_keys(df, search_keys, is_demo_dataset, is_transform=True, silent_mode=True)

        date_column = self._get_date_column(search_keys)
        generated_features = []
        if date_column is not None:
            converter = DateTimeConverter(
                date_column,
                self.date_format,
                self.logger,
                self.bundle,
                generate_cyclical_features=self.generate_search_key_features,
            )
            # Leave original date column values
            df_with_date_features = converter.convert(df, keep_time=True)
            # TODO check if this is correct
            df_with_date_features[date_column] = df[date_column]
            df = df_with_date_features
            generated_features = converter.generated_features

        email_columns = SearchKey.find_all_keys(search_keys, SearchKey.EMAIL)
        if email_columns and self.generate_search_key_features:
            generator = EmailDomainGenerator(email_columns)
            df = generator.generate(df)
            generated_features.extend(generator.generated_features)

        normalizer = Normalizer(self.bundle, self.logger)
        normalizer.true_one_hot_groups = self.add_info.true_one_hot_groups
        normalizer.pseudo_one_hot_groups = self.add_info.pseudo_one_hot_groups
        df, search_keys, generated_features = normalizer.normalize(df, search_keys, generated_features)
        columns_renaming = normalizer.columns_renaming

        df, _ = clean_full_duplicates(df, logger=self.logger, bundle=self.bundle)
        df = self._add_fit_system_record_id(
            df,
            search_keys,
            SYSTEM_RECORD_ID,
            TARGET,
            columns_renaming,
            self.id_columns,
            self.cv,
            self.model_task_type,
            self.logger,
            self.bundle,
        )

        # Sample after sorting by system_record_id for idempotency
        df.sort_values(by=SYSTEM_RECORD_ID, inplace=True)

        if DateTimeConverter.DATETIME_COL in df.columns:
            df = df.drop(columns=DateTimeConverter.DATETIME_COL)

        df = df.rename(columns=columns_renaming)
        generated_features = [columns_renaming.get(c, c) for c in generated_features]
        search_keys = {columns_renaming.get(k, k): v for k, v in search_keys.items()}

        # It uses original columns names!
        df = self.__downsample_for_metrics(df)

        train_df = df.query(f"{EVAL_SET_INDEX} == 0") if eval_set is not None else df
        X_sampled = train_df.drop(columns=[TARGET, EVAL_SET_INDEX], errors="ignore")
        y_sampled = train_df[TARGET].copy()
        enriched_X = X_sampled

        if eval_set is not None:
            for idx in range(len(eval_set)):
                eval_xy_sampled = df.query(f"{EVAL_SET_INDEX} == {idx + 1}")
                eval_X_sampled = eval_xy_sampled.drop(columns=[TARGET, EVAL_SET_INDEX], errors="ignore")
                eval_y_sampled = eval_xy_sampled[TARGET].copy()
                enriched_eval_X = eval_X_sampled
                eval_set_sampled_dict[idx] = (eval_X_sampled, enriched_eval_X, eval_y_sampled)

        return self.__cache_and_return_results(
            datasets_hash,
            X_sampled,
            y_sampled,
            enriched_X,
            eval_set_sampled_dict,
            columns_renaming,
            search_keys,
            generated_features,
        )

    def __get_enriched_from_fit(
        self,
        validated_X: pd.DataFrame,
        validated_y: pd.Series,
        eval_set: list[tuple] | None,
        remove_outliers_calc_metrics: bool | None,
        datasets_hash: str,
    ) -> _EnrichedDataForMetrics:
        eval_set_sampled_dict = {}
        search_keys = self.fit_search_keys.copy()

        rows_to_drop = None
        date_column = self._get_date_column(search_keys)
        has_date = date_column is not None and date_column in validated_X.columns
        self.model_task_type = self.model_task_type or define_task(
            self.df_with_original_index[TARGET], has_date, self.logger, silent=True
        )
        if self._effective_remove_outliers_for_metrics(remove_outliers_calc_metrics):
            rows_to_drop = self.__resolve_target_outlier_rows()

        # index in each dataset (X, eval set) may be reordered and non unique, but index in validated datasets
        # can differs from it
        enriched = self.__enrich_df_with_fit_features(rows_to_drop=rows_to_drop)
        if enriched is None:
            raise RuntimeError(self.bundle.get("features_wasnt_returned"))
        enriched_Xy, generated_features, search_keys = enriched

        validated_Xy = validated_X.copy()
        validated_Xy[TARGET] = validated_y

        selecting_columns = self._selecting_input_and_generated_columns(
            validated_Xy, self.fit_generated_features, keep_input=True
        )
        selecting_columns.extend(
            c
            for c in enriched_Xy.columns
            if (c in self.feature_names_ and c not in selecting_columns and c not in validated_X.columns)
            or c in [EVAL_SET_INDEX, ENTITY_SYSTEM_RECORD_ID, SYSTEM_RECORD_ID]
        )
        selecting_columns_renamed = []
        seen_selecting_columns = set()
        for column in selecting_columns:
            renamed_column = self.fit_columns_renaming.get(column, column)
            if renamed_column in enriched_Xy.columns and renamed_column not in seen_selecting_columns:
                selecting_columns_renamed.append(renamed_column)
                seen_selecting_columns.add(renamed_column)

        etalon_columns_renamed = self._get_etalon_columns_renamed(self.fit_columns_renaming or {}, enriched_Xy.columns)
        columns_for_metrics = []
        seen_metrics_columns = set()
        for column in etalon_columns_renamed + selecting_columns_renamed:
            if column not in seen_metrics_columns:
                columns_for_metrics.append(column)
                seen_metrics_columns.add(column)
        enriched_Xy = enriched_Xy[columns_for_metrics]

        # Handle eval sets extraction based on EVAL_SET_INDEX
        enriched_eval_sets = {}
        if EVAL_SET_INDEX in enriched_Xy.columns:
            eval_set_indices = list(enriched_Xy[EVAL_SET_INDEX].unique())
            for eval_set_index in eval_set_indices:
                if eval_set_index == 0:
                    continue
                enriched_eval_set = enriched_Xy.loc[enriched_Xy[EVAL_SET_INDEX] == eval_set_index].copy()
                enriched_eval_sets[eval_set_index] = enriched_eval_set
            enriched_Xy = enriched_Xy.loc[enriched_Xy[EVAL_SET_INDEX] == 0].copy()

        # X_sampled must contain all etalon columns for baseline metrics (regardless of select_features).
        x_columns = [c for c in etalon_columns_renamed if c in enriched_Xy.columns]
        X_sampled = enriched_Xy[x_columns].copy()
        y_sampled = enriched_Xy[TARGET].copy()
        enriched_X = enriched_Xy.drop(columns=[TARGET, EVAL_SET_INDEX], errors="ignore")
        enriched_X_columns = enriched_X.columns.to_list()

        self.logger.info(f"Shape of enriched_X: {enriched_X.shape}")
        self.logger.info(f"Shape of X after sampling: {X_sampled.shape}")
        self.logger.info(f"Shape of y after sampling: {len(y_sampled)}")

        if eval_set is not None:
            enumerated_eval_set: dict[int, tuple[pd.DataFrame, pd.Series]] = {}
            for idx, eval_pair in enumerate(eval_set):
                enumerated_eval_set[idx + 1] = eval_pair
            if len(enriched_eval_sets) != len(enumerated_eval_set):
                eval_set_without_oot = {i: es for i, es in enumerated_eval_set.items() if not es[1].isna().all()}
                if len(enriched_eval_sets) != len(eval_set_without_oot):
                    raise ValidationError(
                        self.bundle.get("metrics_eval_set_count_diff").format(
                            len(enriched_eval_sets), len(enumerated_eval_set)
                        )
                    )
                enumerated_eval_set = eval_set_without_oot

            for idx in enumerated_eval_set.keys():
                eval_X_sampled = enriched_eval_sets[idx][x_columns].copy()
                eval_y_sampled = enriched_eval_sets[idx][TARGET].copy()
                enriched_eval_X = enriched_eval_sets[idx][enriched_X_columns].copy()
                eval_set_sampled_dict[idx - 1] = (eval_X_sampled, enriched_eval_X, eval_y_sampled)

        return self.__cache_and_return_results(
            datasets_hash,
            X_sampled,
            y_sampled,
            enriched_X,
            eval_set_sampled_dict,
            self.fit_columns_renaming,
            search_keys,
            generated_features,
        )

    def __get_enriched_from_transform(
        self,
        validated_X: pd.DataFrame,
        validated_y: pd.Series,
        eval_set: list[tuple] | None,
        exclude_features_sources: list[str] | None,
        progress_bar: ProgressBar | None,
        progress_callback: Callable[[SearchProgress], Any] | None,
        exclude_oot: bool,
        datasets_hash: str,
        exclude_features: list[str] | None = None,
    ) -> _EnrichedDataForMetrics:
        has_eval_set = eval_set is not None

        self.logger.info(f"Transform {'with' if has_eval_set else 'without'} eval_set")

        # Prepare
        df = self.__combine_train_and_eval_sets(validated_X, validated_y, eval_set)

        if exclude_oot and EVAL_SET_INDEX in df.columns:
            for eval_index in df[EVAL_SET_INDEX].unique():
                if eval_index == 0:
                    continue
                eval_df = df.query(f"{EVAL_SET_INDEX} == {eval_index}")
                if eval_df[TARGET].isna().all():
                    df = df.query(f"{EVAL_SET_INDEX} != {eval_index}")

        df, _ = clean_full_duplicates(df, logger=self.logger, bundle=self.bundle)
        df = self.__downsample_for_metrics(df)

        # Transform
        enriched_df, columns_renaming, generated_features, search_keys = self.__inner_transform(
            X=df.drop(columns=[TARGET]),
            y=df[TARGET],
            exclude_features_sources=exclude_features_sources,
            exclude_features=exclude_features,
            silent_mode=True,
            metrics_calculation=True,
            progress_bar=progress_bar,
            progress_callback=progress_callback,
            add_fit_system_record_id=True,
        )
        if enriched_df is None or len(enriched_df) == 0 or len(enriched_df.columns) == 0:
            self.logger.warning(f"Empty enriched dataframe returned: {enriched_df}, returning None")
            return None

        x_columns = [
            c
            for c in (validated_X.columns.tolist() + generated_features + [SYSTEM_RECORD_ID])
            if c in enriched_df.columns
        ]

        X_sampled, y_sampled, enriched_X = self.__extract_train_data(enriched_df, x_columns)
        eval_set_sampled_dict = self.__extract_eval_data(
            enriched_df,
            x_columns,
            enriched_X.columns.tolist(),
            len(eval_set) if has_eval_set else 0,
            skip_empty_or_oot=exclude_oot,
        )

        search_keys = {columns_renaming.get(k, k): v for k, v in search_keys.items()}

        return self.__cache_and_return_results(
            datasets_hash,
            X_sampled,
            y_sampled,
            enriched_X,
            eval_set_sampled_dict,
            columns_renaming,
            search_keys,
            generated_features,
        )

    def __combine_train_and_eval_sets(
        self, X: pd.DataFrame, y: pd.Series | None = None, eval_set: list[tuple] | None = None
    ) -> pd.DataFrame:
        df = X.copy()
        if y is not None:
            df[TARGET] = y
        if not eval_set:
            return df

        df[EVAL_SET_INDEX] = 0

        for idx, eval_pair in enumerate(eval_set):
            eval_x, eval_y = eval_pair
            eval_df_with_index = eval_x.copy()
            eval_df_with_index[TARGET] = eval_y
            eval_df_with_index[EVAL_SET_INDEX] = idx + 1
            df = pd.concat([df, eval_df_with_index])

        return df

    def __downsample_for_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        force_downsampling = self.__use_force_downsampling(df)

        sample_columns = SampleColumns(
            ids=self.id_columns,
            date=self._get_date_column(self.search_keys),
            target=TARGET,
            eval_set_index=EVAL_SET_INDEX,
        )

        return sample(
            df,
            self.model_task_type,
            self.cv,
            self.sample_config,
            sample_columns,
            self.random_state,
            force_downsampling=force_downsampling,
            balance=False,
            logger=self.logger,
            bundle=self.bundle,
            warning_callback=self.__log_warning,
        )

    def __use_force_downsampling(self, df: pd.DataFrame) -> bool:
        num_samples = _num_samples(df)
        return (
            not self.disable_force_downsampling
            and self.columns_for_online_api is not None
            and num_samples > Dataset.FORCE_SAMPLE_SIZE
        )

    def __extract_train_data(
        self, enriched_df: pd.DataFrame, x_columns: list[str]
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        if EVAL_SET_INDEX in enriched_df.columns:
            enriched_Xy = enriched_df.query(f"{EVAL_SET_INDEX} == 0")
        else:
            enriched_Xy = enriched_df
        X_sampled = enriched_Xy[x_columns].copy()
        y_sampled = enriched_Xy[TARGET].copy()
        enriched_X = enriched_Xy.drop(columns=[TARGET, EVAL_SET_INDEX], errors="ignore")
        return X_sampled, y_sampled, enriched_X

    def __extract_eval_data(
        self,
        enriched_df: pd.DataFrame,
        x_columns: list[str],
        enriched_X_columns: list[str],
        eval_set_len: int,
        skip_empty_or_oot: bool = False,
    ) -> dict[int, tuple]:
        eval_set_sampled_dict = {}

        for idx in range(eval_set_len):
            enriched_eval_xy = enriched_df.query(f"{EVAL_SET_INDEX} == {idx + 1}")
            if skip_empty_or_oot:
                if len(enriched_eval_xy) == 0:
                    continue
                if TARGET in enriched_eval_xy.columns and enriched_eval_xy[TARGET].isna().all():
                    continue
            eval_x_sampled = enriched_eval_xy[x_columns].copy()
            eval_y_sampled = enriched_eval_xy[TARGET].copy()
            enriched_eval_x = enriched_eval_xy[enriched_X_columns].copy()
            eval_set_sampled_dict[idx] = (eval_x_sampled, enriched_eval_x, eval_y_sampled)

        return eval_set_sampled_dict

    def __cache_and_return_results(
        self,
        datasets_hash: str,
        X_sampled: pd.DataFrame,
        y_sampled: pd.Series,
        enriched_X: pd.DataFrame,
        eval_set_sampled_dict: dict[int, tuple],
        columns_renaming: dict[str, str],
        search_keys: dict[str, SearchKey],
        generated_features: list[str],
    ) -> _EnrichedDataForMetrics:

        self.__cached_sampled_datasets[datasets_hash] = (
            X_sampled,
            y_sampled,
            enriched_X,
            eval_set_sampled_dict,
            search_keys,
            columns_renaming,
            generated_features,
        )

        return self.__mk_sampled_data_tuple(
            X_sampled, y_sampled, enriched_X, eval_set_sampled_dict, search_keys, columns_renaming, generated_features
        )

    def __mk_sampled_data_tuple(
        self,
        X_sampled: pd.DataFrame,
        y_sampled: pd.Series,
        enriched_X: pd.DataFrame,
        eval_set_sampled_dict: dict,
        search_keys: dict,
        columns_renaming: dict[str, str],
        generated_features: list[str],
    ):
        return FeaturesEnricher._EnrichedDataForMetrics(
            X_sampled=X_sampled,
            y_sampled=y_sampled,
            enriched_X=enriched_X,
            eval_set_sampled_dict=eval_set_sampled_dict,
            search_keys=search_keys,
            columns_renaming=columns_renaming,
            generated_features=generated_features,
        )

    def get_search_id(self) -> str | None:
        """Returns search_id of the fitted enricher. Not available before a successful fit."""
        return self._search_task.search_task_id if self._search_task else None

    def get_features_info(self) -> pd.DataFrame:
        """Returns pandas.DataFrame with SHAP values and other info for each feature.

        Includes important client features and selected features from data sources.
        """
        if self._search_task is None or self._search_task.summary is None:
            msg = self.bundle.get("features_unfitted_enricher")
            self.logger.warning(msg)
            raise NotFittedError(msg)

        return self.features_info

    def get_progress(self, search_task: SearchTask | None = None) -> SearchProgress:
        search_task = search_task or self._search_task
        if search_task is not None:
            return search_task.get_progress(self._get_trace_id())

    def display_transactional_transform_api(self, only_online_sources=False):
        if self.api_key is None:
            raise ValidationError(self.bundle.get("transactional_transform_unregistered"))
        if self._search_task is None:
            raise ValidationError(self.bundle.get("transactional_transform_unfited"))

        def key_example(key: SearchKey):
            if key == SearchKey.COUNTRY:
                return "US"
            if key == SearchKey.DATE:
                return "2020-01-01"
            if key == SearchKey.DATETIME:
                return "2020-01-01T00:12:00"
            if key == SearchKey.EMAIL:
                return "test@email.com"
            if key == SearchKey.HEM:
                return "test_hem"
            if key == SearchKey.IP:
                return "127.0.0.1"
            if key == SearchKey.PHONE:
                return "1029384756"
            if key == SearchKey.POSTAL_CODE:
                return "12345678"
            return "test_value"

        file_metadata = self._search_task.get_file_metadata(time.time_ns())

        def get_column_meta(column_name: str) -> FileColumnMetadata:
            for c in file_metadata.columns:
                if c.name == column_name:
                    return c

        search_keys = file_metadata.search_types()
        if SearchKey.IPV6_ADDRESS in search_keys:
            search_keys.pop(SearchKey.IPV6_ADDRESS, None)

        search_keys_with_values = dict()
        for sk_type, sk_name in search_keys.items():
            if sk_type == SearchKey.IPV6_ADDRESS:
                continue

            sk_meta = get_column_meta(sk_name)
            if sk_meta is None:
                search_keys_with_values[sk_type.name] = [{"name": sk_name, "value": key_example(sk_type)}]
            else:
                if sk_meta.isUnnest:
                    search_keys_with_values[sk_type.name] = [
                        {"name": name, "value": key_example(sk_type)} for name in sk_meta.unnestKeyNames
                    ]
                else:
                    search_keys_with_values[sk_type.name] = [
                        {
                            "name": sk_meta.originalName,
                            "value": key_example(sk_type),
                        }
                    ]

        keys_section = json.dumps(search_keys_with_values)
        features_for_transform = self._search_task.get_features_for_transform()
        if features_for_transform:
            original_features_for_transform = [
                c.originalName or c.name for c in file_metadata.columns if c.name in features_for_transform
            ]
            features_section = (
                ', "features": {'
                + ", ".join([f'"{feature}": "test_value"' for feature in original_features_for_transform])
                + "}"
            )
        else:
            features_section = ""

        search_id = self._search_task.search_task_id
        api_example = f"""
{Format.BOLD}Shell{Format.END}:

curl 'https://search.upgini.com/online/api/http_inference_trigger?search_id={search_id}' \\
    -H 'Authorization: ***' \\
    -H 'Content-Type: application/json' \\
    -d '{{"search_keys": {keys_section}{features_section}, "only_online_sources": {str(only_online_sources).lower()}}}'

{Format.BOLD}Python{Format.END}:

import requests

response = requests.post(
    url='https://search.upgini.com/online/api/http_inference_trigger?search_id={search_id}',
    headers={{'Authorization': '***'}},
    json={{"search_keys": {keys_section}{features_section}, "only_online_sources": {only_online_sources}}}
)
if response.status_code == 200:
    print(response.json())
"""
        print(api_example)

    def _get_copy_of_runtime_parameters(self) -> RuntimeParameters:
        return RuntimeParameters(properties=self.runtime_parameters.properties.copy())

    def __inner_transform(
        self,
        X: pd.DataFrame,
        *,
        y: pd.Series | None = None,
        exclude_features_sources: list[str] | None = None,
        exclude_features: list[str] | None = None,
        metrics_calculation: bool = False,
        silent_mode: bool = False,
        progress_bar: ProgressBar | None = None,
        progress_callback: Callable[[SearchProgress], Any] | None = None,
        add_fit_system_record_id: bool = False,
        keep_input: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, str], list[str], dict[str, SearchKey]]:
        if self._search_task is None:
            raise NotFittedError(self.bundle.get("transform_unfitted_enricher"))
        features_meta = self._search_task.get_all_features_metadata_v2()
        if features_meta is None:
            raise NotFittedError(self.bundle.get("transform_unfitted_enricher"))

        start_time = time.time()
        self.logger.info("Start transform")

        search_keys = self.search_keys.copy()

        self.__validate_search_keys(search_keys, self.search_id)

        validated_X, validated_y, validated_eval_set = self._validate_train_eval(X, y, eval_set=None, is_transform=True)
        df = self.__combine_train_and_eval_sets(validated_X, validated_y, validated_eval_set)

        validated_Xy = df.copy()

        self.__log_debug_information(
            validated_X,
            validated_y,
            exclude_features_sources=exclude_features_sources,
            exclude_features=exclude_features,
        )

        # If there are no important features, return original dataframe
        if len(self.feature_names_) == 0:
            msg = self.bundle.get("no_important_features_for_transform")
            self.__log_warning(msg, show_support_link=True)
            return None, {}, [], search_keys

        if self._has_paid_features(exclude_features_sources, exclude_features):
            msg = self.bundle.get("transform_with_paid_features")
            self.logger.warning(msg)
            self.__display_support_link(msg)
            return None, {}, [], search_keys

        fit_left_columns = [ENTITY_SYSTEM_RECORD_ID]
        if self.df_with_original_index is not None:
            if EVAL_SET_INDEX in self.df_with_original_index.columns:
                fit_left_columns.append(EVAL_SET_INDEX)
            for col in self.fit_generated_features or []:
                if col in self.df_with_original_index.columns:
                    fit_left_columns.append(col)
        fit_enriched = self.__enrich_df_with_fit_features(left_columns=fit_left_columns)

        # Reuse fit enrichment when transforming the same train / eval / OOT object
        # that was already uploaded on fit (avoids a second backend search + quota use).
        fit_dataset_index = self._find_fit_dataset_index(X)
        if fit_dataset_index is not None:
            from_fit = self.__get_transform_from_fit(
                validated_X,
                validated_y,
                fit_dataset_index,
                exclude_features_sources,
                exclude_features,
                keep_input,
                add_fit_system_record_id,
                metrics_calculation=metrics_calculation,
                enriched=fit_enriched,
            )
            if from_fit is not None:
                return from_fit

        online_api_features = [fm.name for fm in features_meta if fm.from_online_api and fm.shap_value > 0]
        if len(online_api_features) > 0:
            self.logger.warning(
                f"There are important features for transform, that generated by online API: {online_api_features}"
            )
            msg = self.bundle.get("online_api_features_transform").format(online_api_features)
            self.logger.warning(msg)
            print(msg)
            self.display_transactional_transform_api(only_online_sources=True)

        is_demo_dataset = hash_input(df) in DEMO_DATASET_HASHES

        columns_to_drop = [
            c for c in df.columns if c in self.feature_names_ and c in self.external_source_feature_names
        ]
        if len(columns_to_drop) > 0:
            msg = self.bundle.get("x_contains_enriching_columns").format(columns_to_drop)
            self.logger.warning(msg)
            print(msg)
            df = df.drop(columns=columns_to_drop)

        if self.id_columns is not None and self.cv is not None and self.cv.is_time_series():
            search_keys.update({col: SearchKey.CUSTOM_KEY for col in self.id_columns if col not in search_keys})

        search_keys = self.__prepare_search_keys(
            df, search_keys, is_demo_dataset, is_transform=True, silent_mode=silent_mode
        )

        df = self.__handle_index_search_keys(df, search_keys)

        if DEFAULT_INDEX in df.columns:
            msg = self.bundle.get("unsupported_index_column")
            self.logger.info(msg)
            print(msg)
            df.drop(columns=DEFAULT_INDEX, inplace=True)
            validated_Xy.drop(columns=DEFAULT_INDEX, inplace=True)

        df = self.__add_country_code(df, search_keys)

        generated_features = []
        date_column = self._get_date_column(search_keys)
        if date_column is not None:
            converter = DateTimeConverter(
                date_column,
                self.date_format,
                self.logger,
                bundle=self.bundle,
                generate_cyclical_features=self.generate_search_key_features,
            )
            df = converter.convert(df, keep_time=True)
            generated_features.extend(converter.generated_features)
        else:
            self.logger.info("Input dataset hasn't date column")
            if self.__should_add_date_column():
                df = self._add_current_date_as_key(df, search_keys, self.bundle, silent=True)
            else:
                self.__validate_ts_cv_requires_date()

        email_columns = SearchKey.find_all_keys(search_keys, SearchKey.EMAIL)
        if email_columns and self.generate_search_key_features:
            generator = EmailDomainGenerator(email_columns)
            df = generator.generate(df)
            generated_features.extend(generator.generated_features)

        normalizer = Normalizer(self.bundle, self.logger)
        normalizer.true_one_hot_groups = self.add_info.true_one_hot_groups
        normalizer.pseudo_one_hot_groups = self.add_info.pseudo_one_hot_groups
        df, search_keys, generated_features = normalizer.normalize(df, search_keys, generated_features)
        columns_renaming = normalizer.columns_renaming

        # If there are no external features, we don't call backend on transform
        external_features = [fm for fm in features_meta if fm.shap_value > 0 and fm.source != "etalon"]
        if len(external_features) == 0:
            self.logger.warning(
                "No external features found, returning original dataframe"
                f" with generated important features: {self.feature_names_}"
            )
            df = df.rename(columns=columns_renaming)
            generated_features = [columns_renaming.get(c, c) for c in generated_features]
            search_keys = {columns_renaming.get(c, c): t for c, t in search_keys.items()}
            selecting_columns = self._selecting_input_and_generated_columns(
                validated_Xy,
                generated_features,
                keep_input,
                is_transform=True,
                metrics_calculation=metrics_calculation,
            )
            self.logger.warning(f"Filtered columns by existance in dataframe: {selecting_columns}")
            if add_fit_system_record_id:
                df = self._add_fit_system_record_id(
                    df,
                    search_keys,
                    SYSTEM_RECORD_ID,
                    TARGET,
                    columns_renaming,
                    self.id_columns,
                    self.cv,
                    self.model_task_type,
                    self.logger,
                    self.bundle,
                )
                selecting_columns.append(SYSTEM_RECORD_ID)
            return df[selecting_columns], columns_renaming, generated_features, search_keys

        # Don't pass all features in backend on transform
        runtime_parameters = self._get_copy_of_runtime_parameters()
        features_for_transform = [
            f
            for f in self._search_task.get_features_for_transform()
            if f not in get_derived_search_key_columns(search_keys)
        ]
        if features_for_transform:
            missing_features_for_transform = [
                columns_renaming.get(f) or f for f in features_for_transform if f not in df.columns
            ]
            if TARGET in missing_features_for_transform:
                raise ValidationError(self.bundle.get("missing_target_for_transform"))

            if len(missing_features_for_transform) > 0:
                raise ValidationError(
                    self.bundle.get("missing_features_for_transform").format(missing_features_for_transform)
                )
        features_for_embeddings = self._search_task.get_features_for_embeddings()
        if features_for_embeddings:
            runtime_parameters.properties["features_for_embeddings"] = ",".join(features_for_embeddings)
        features_for_transform = [f for f in features_for_transform if f not in search_keys.keys()]

        columns_for_system_record_id = self.__transform_match_columns(search_keys, features_for_transform)

        df[ENTITY_SYSTEM_RECORD_ID] = pd.util.hash_pandas_object(df[columns_for_system_record_id], index=False).astype(
            "float64"
        )

        features_not_to_pass = []
        if add_fit_system_record_id:
            df = self._add_fit_system_record_id(
                df,
                search_keys,
                SYSTEM_RECORD_ID,
                TARGET,
                columns_renaming,
                self.id_columns,
                self.cv,
                self.model_task_type,
                self.logger,
                self.bundle,
            )
            df = df.rename(columns={SYSTEM_RECORD_ID: SORT_ID})
            features_not_to_pass.append(SORT_ID)

        lookup = None
        unmatched_mask = np.ones(len(df), dtype=bool)
        if fit_enriched is not None:
            enriched_Xy, fit_generated, _ = fit_enriched
            lookup_exclude = {
                TARGET,
                EVAL_SET_INDEX,
                SYSTEM_RECORD_ID,
                ENTITY_SYSTEM_RECORD_ID,
                SORT_ID,
                DateTimeConverter.DATETIME_COL,
                MATCH_HASH,
            }
            generated_set = set(fit_generated)
            feature_cols = [c for c in enriched_Xy.columns if c not in lookup_exclude and c not in generated_set]
            lookup = self.__fit_feature_lookup(df, columns_for_system_record_id, feature_cols, enriched_Xy)
            if lookup is not None and len(lookup) > 0:
                unmatched_mask = self.__unmatched_transform_mask(df, lookup)
            del enriched_Xy
        del fit_enriched

        reused_count = int((~unmatched_mask).sum())
        unmatched_count = int(unmatched_mask.sum())
        self.logger.info(f"Fit enrichment reuse: reused={reused_count}, send_to_transform={unmatched_count}")

        if not metrics_calculation and unmatched_count > 0:
            if not self.__check_transform_quota(unmatched_count):
                return None, {}, [], {}

        system_columns_with_original_index = [ENTITY_SYSTEM_RECORD_ID] + generated_features
        if add_fit_system_record_id:
            system_columns_with_original_index.append(SORT_ID)

        df_before_explode = df[system_columns_with_original_index]

        result_features = None
        unnest_search_keys: dict[str, list[str]] = {}
        if unmatched_count > 0:
            work_df = df if unmatched_mask.all() else df.iloc[unmatched_mask].copy()

            # Explode multiple search keys
            work_df, unnest_search_keys = self._explode_multiple_search_keys(work_df, search_keys, columns_renaming)

            # Convert search keys and generate features on them

            email_column = self._get_email_column(search_keys)
            hem_column = self._get_hem_column(search_keys)
            if email_column:
                converter = EmailSearchKeyConverter(
                    email_column,
                    hem_column,
                    search_keys,
                    columns_renaming,
                    list(unnest_search_keys.keys()),
                    self.logger,
                )
                work_df = converter.convert(work_df)

            ip_column = self._get_ip_column(search_keys)
            if ip_column:
                converter = IpSearchKeyConverter(
                    ip_column,
                    search_keys,
                    columns_renaming,
                    list(unnest_search_keys.keys()),
                    self.bundle,
                    self.logger,
                )
                work_df = converter.convert(work_df)

            date_features = []
            for col in features_for_transform:
                if DateTimeConverter(col).is_datetime(work_df):
                    work_df[col] = DateTimeConverter(col).to_date_string(work_df)
                    date_features.append(col)

            meaning_types = {}
            meaning_types.update(
                {
                    col: FileColumnMeaningType.FEATURE
                    for col in features_for_transform
                    if col not in date_features and col not in generated_features
                }
            )
            meaning_types.update({col: FileColumnMeaningType.GENERATED_FEATURE for col in generated_features})
            meaning_types.update({col: FileColumnMeaningType.DATE_FEATURE for col in date_features})
            meaning_types.update({col: key.value for col, key in search_keys.items()})

            features_not_to_pass.extend(
                [
                    c
                    for c in work_df.columns
                    if c not in search_keys.keys()
                    and c not in features_for_transform
                    and c not in [ENTITY_SYSTEM_RECORD_ID, SEARCH_KEY_UNNEST]
                ]
            )

            if DateTimeConverter.DATETIME_COL in work_df.columns:
                work_df = work_df.drop(columns=DateTimeConverter.DATETIME_COL)

            # search keys might be changed after explode
            columns_for_system_record_id = self.__transform_match_columns(search_keys, features_for_transform)
            work_df[SYSTEM_RECORD_ID] = pd.util.hash_pandas_object(
                work_df[columns_for_system_record_id], index=False
            ).astype("float64")
            meaning_types[SYSTEM_RECORD_ID] = FileColumnMeaningType.SYSTEM_RECORD_ID
            meaning_types[ENTITY_SYSTEM_RECORD_ID] = FileColumnMeaningType.ENTITY_SYSTEM_RECORD_ID
            if SEARCH_KEY_UNNEST in work_df.columns:
                meaning_types[SEARCH_KEY_UNNEST] = FileColumnMeaningType.UNNEST_KEY

            work_df = work_df.reset_index(drop=True)

            combined_search_keys = combine_search_keys(search_keys.keys())

            df_without_features = work_df.drop(columns=features_not_to_pass, errors="ignore")

            df_without_features, full_duplicates_warning = clean_full_duplicates(
                df_without_features, is_transform=True, logger=self.logger, bundle=self.bundle
            )
            if not silent_mode and full_duplicates_warning:
                self.__log_warning(full_duplicates_warning)

            del work_df
            gc.collect()

            def invoke_validation(validation_df: pd.DataFrame):

                dataset = Dataset(
                    "sample_" + str(uuid.uuid4()),
                    df=validation_df,
                    meaning_types=meaning_types,
                    search_keys=combined_search_keys,
                    unnest_search_keys=unnest_search_keys,
                    id_columns=self.__get_renamed_id_columns(columns_renaming),
                    date_column=self._get_date_column(search_keys),
                    date_format=self.date_format,
                    sample_config=self.sample_config,
                    rest_client=self.rest_client,
                    logger=self.logger,
                    bundle=self.bundle,
                    warning_callback=self.__log_warning,
                )
                dataset.columns_renaming = columns_renaming

                validation_task = self._search_task.validation(
                    self._get_trace_id(),
                    dataset,
                    start_time=start_time,
                    extract_features=True,
                    runtime_parameters=runtime_parameters,
                    exclude_features_sources=exclude_features_sources,
                    exclude_features=exclude_features,
                    metrics_calculation=metrics_calculation,
                    silent_mode=silent_mode,
                    progress_bar=progress_bar,
                    progress_callback=progress_callback,
                )

                del validation_df, dataset
                gc.collect()

                if not silent_mode:
                    print(self.bundle.get("polling_transform_task").format(validation_task.search_task_id))
                    if not self.__is_registered:
                        print(self.bundle.get("polling_unregister_information"))

                progress = self.get_progress(validation_task)
                progress.recalculate_eta(time.time() - start_time)
                if progress_bar is not None:
                    progress_bar.progress = progress.to_progress_bar()
                if progress_callback is not None:
                    progress_callback(progress)
                prev_progress: SearchProgress | None = None
                polling_period_seconds = 1
                try:
                    while progress.stage != ProgressStage.DOWNLOADING.value:
                        if prev_progress is None or prev_progress.percent != progress.percent:
                            progress.recalculate_eta(time.time() - start_time)
                        else:
                            progress.update_eta(prev_progress.eta - polling_period_seconds)
                        prev_progress = progress
                        if progress_bar is not None:
                            progress_bar.progress = progress.to_progress_bar()
                        if progress_callback is not None:
                            progress_callback(progress)
                        if progress.stage == ProgressStage.FAILED.value:
                            raise Exception(progress.error_message)
                        time.sleep(polling_period_seconds)
                        progress = self.get_progress(validation_task)
                except KeyboardInterrupt as e:
                    print(self.bundle.get("search_stopping"))
                    self.rest_client.stop_search_task_v2(self._get_trace_id(), validation_task.search_task_id)
                    self.logger.warning(f"Search {validation_task.search_task_id} stopped by user")
                    print(self.bundle.get("search_stopped"))
                    raise e

                validation_task.poll_result(self._get_trace_id(), quiet=True)

                seconds_left = time.time() - start_time
                progress = SearchProgress(97.0, ProgressStage.DOWNLOADING, seconds_left)
                if progress_bar is not None:
                    progress_bar.progress = progress.to_progress_bar()
                if progress_callback is not None:
                    progress_callback(progress)

                if not silent_mode:
                    print(self.bundle.get("transform_start"))

                return validation_task.get_all_validation_raw_features(self._get_trace_id(), metrics_calculation)

            if len(df_without_features) <= Dataset.MAX_ROWS:
                result_features = invoke_validation(df_without_features)
            else:
                self.logger.warning(
                    f"Dataset has more than {Dataset.MAX_ROWS} rows: {len(df_without_features)}, "
                    f"splitting into chunks of {Dataset.MAX_ROWS} rows"
                )
                result_features_list = []

                for i in range(0, len(df_without_features), Dataset.MAX_ROWS):
                    chunk = df_without_features.iloc[i : i + Dataset.MAX_ROWS]
                    result_features_list.append(invoke_validation(chunk))
                result_features = pd.concat(result_features_list)

        del df
        gc.collect()

        # Attach generated ids without a second full-width copy of validated_Xy.
        df_before_explode.rename(columns=columns_renaming, inplace=True)
        generated_features = [columns_renaming.get(c, c) for c in generated_features]
        combined_df = validated_Xy.copy()
        for col in df_before_explode.columns:
            combined_df[col] = df_before_explode[col].to_numpy()
        del df_before_explode

        unmatched_part = None
        if unmatched_count > 0:
            unmatched_part = self.__enrich(
                combined_df.iloc[unmatched_mask],
                result_features,
                how="left",
            )

        if unmatched_mask.all() and unmatched_part is not None:
            result = unmatched_part
        else:
            base_cols = set(combined_df.columns)
            if reused_count > 0 and lookup is not None:
                self.__attach_fit_lookup(combined_df, lookup, exclude_features_sources, exclude_features)
            if unmatched_part is not None:
                ads_cols = [c for c in unmatched_part.columns if c not in base_cols]
                pos = np.flatnonzero(unmatched_mask)
                for col in ads_cols:
                    if col in combined_df.columns:
                        target_dtype = combined_df[col].dtype
                    elif lookup is not None and col in lookup.columns:
                        target_dtype = lookup[col].dtype
                    else:
                        target_dtype = unmatched_part[col].dtype
                    if col not in combined_df.columns:
                        combined_df[col] = pd.Series(index=combined_df.index, dtype=target_dtype)
                    values = unmatched_part[col]
                    if values.dtype != combined_df[col].dtype:
                        try:
                            values = values.astype(combined_df[col].dtype)
                        except (TypeError, ValueError):
                            if is_numeric_dtype(combined_df[col].dtype):
                                values = pd.to_numeric(values, errors="coerce").astype(combined_df[col].dtype)
                            else:
                                values = values.astype(object)
                    combined_df.iloc[pos, combined_df.columns.get_loc(col)] = values.to_numpy()
            result = combined_df
        result.index = validated_Xy.index
        result.index.name = validated_Xy.index.name

        return self.__finalize_transform_result(
            result,
            validated_Xy,
            generated_features,
            columns_renaming,
            search_keys,
            keep_input,
            add_fit_system_record_id,
            metrics_calculation=metrics_calculation,
        )

    def _selecting_input_and_generated_columns(
        self,
        validated_Xy: pd.DataFrame,
        generated_features: list[str],
        keep_input: bool,
        is_transform: bool = False,
        metrics_calculation: bool = False,
    ):
        file_meta = self._search_task.get_file_metadata(self._get_trace_id())
        fit_dropped_features = self.fit_dropped_features or file_meta.droppedColumns or []
        fit_input_columns = {c.originalName for c in file_meta.columns}
        original_dropped_features = [self.fit_columns_renaming.get(c, c) for c in fit_dropped_features]
        true_one_hot_features = (
            [f for group in self.add_info.true_one_hot_groups.values() for f in group]
            if self.add_info.true_one_hot_groups is not None
            else []
        )
        new_columns_on_transform = [
            c
            for c in validated_Xy.columns
            if c not in fit_input_columns and c not in original_dropped_features and c not in true_one_hot_features
        ]
        fit_original_search_keys = self._get_fit_search_keys_with_original_names()

        selected_generated_features = [c for c in generated_features if c in self.feature_names_]
        selected_true_one_hot_features = (
            [
                c
                for cat_feature, group in self.add_info.true_one_hot_groups.items()
                for c in group
                if cat_feature in self.feature_names_
            ]
            if self.add_info.true_one_hot_groups
            else []
        )
        selected_pseudo_one_hot_features = (
            [
                feature
                for group in self.add_info.pseudo_one_hot_groups.values()
                if any(f in self.feature_names_ for f in group)
                for feature in group
            ]
            if self.add_info.pseudo_one_hot_groups is not None
            else []
        )

        if keep_input is True:
            # Metrics baseline needs all client columns regardless of select_features
            # (same as fit path keeping all etalon columns for baseline).
            selected_input_columns = [
                c
                for c in validated_Xy.columns
                if metrics_calculation
                or not self.fit_select_features
                or c in self.feature_names_
                or (c in new_columns_on_transform and is_transform)
                or c in fit_original_search_keys
                or c in (self.id_columns or [])
                or c in [EVAL_SET_INDEX, TARGET]  # transform for metrics calculation
                or c == self.baseline_score_column
            ]
        else:
            selected_input_columns = []

        if DEFAULT_INDEX in selected_input_columns:
            selected_input_columns.remove(DEFAULT_INDEX)

        selected_input_columns = [
            c
            for c in selected_input_columns
            if c not in selected_generated_features
            and c not in selected_true_one_hot_features
            and c not in selected_pseudo_one_hot_features
        ]

        return (
            selected_input_columns
            + selected_generated_features
            + selected_true_one_hot_features
            + selected_pseudo_one_hot_features
        )

    def _validate_empty_search_keys(self, search_keys: dict[str, SearchKey], is_transform: bool = False):
        if (search_keys is None or len(search_keys) == 0) and self.country_code is None:
            if is_transform:
                self.logger.debug("Transform started without search_keys")
            else:
                self.logger.warning("search_keys not provided")

    def __validate_search_keys(self, search_keys: dict[str, SearchKey], search_id: str | None = None):
        key_types = search_keys.values()

        # Multiple search keys allowed only for PHONE, IP, POSTAL_CODE, EMAIL, HEM
        multi_keys = [key for key, count in Counter(key_types).items() if count > 1]
        for multi_key in multi_keys:
            if multi_key not in [
                SearchKey.PHONE,
                SearchKey.IP,
                SearchKey.POSTAL_CODE,
                SearchKey.EMAIL,
                SearchKey.HEM,
                SearchKey.CUSTOM_KEY,
            ]:
                msg = self.bundle.get("unsupported_multi_key").format(multi_key)
                self.logger.warning(msg)
                raise ValidationError(msg)

        if SearchKey.DATE in key_types and SearchKey.DATETIME in key_types:
            msg = self.bundle.get("date_and_datetime_simultanious")
            self.logger.warning(msg)
            raise ValidationError(msg)

        if SearchKey.EMAIL in key_types and SearchKey.HEM in key_types:
            msg = self.bundle.get("email_and_hem_simultanious")
            self.logger.warning(msg)
            raise ValidationError(msg)

        if SearchKey.POSTAL_CODE in key_types and SearchKey.COUNTRY not in key_types and self.country_code is None:
            msg = self.bundle.get("postal_code_without_country")
            self.logger.warning(msg)
            raise ValidationError(msg)

        # for key_type in SearchKey.__members__.values():
        #     if key_type != SearchKey.CUSTOM_KEY and list(key_types).count(key_type) > 1:
        #         msg = self.bundle.get("multiple_search_key").format(key_type)
        #         self.logger.warning(msg)
        #         raise ValidationError(msg)

        # non_personal_keys = set(SearchKey.__members__.values()) - set(SearchKey.personal_keys())
        # if (
        #     not self.__is_registered
        #     and not is_demo_dataset
        #     and len(set(key_types).intersection(non_personal_keys)) == 0
        # ):
        #     msg = self.bundle.get("unregistered_only_personal_keys")
        #     self.logger.warning(msg + f" Provided search keys: {key_types}")
        #     raise ValidationError(msg)

    @property
    def __is_registered(self) -> bool:
        return self.api_key is not None and self.api_key != ""

    def __log_warning(self, message: str, show_support_link: bool = False):
        warning_num = self.warning_counter.increment()
        formatted_message = f"WARNING #{warning_num}: {message}\n"
        if show_support_link:
            self.__display_support_link(formatted_message)
        else:
            print(formatted_message)
        self.logger.warning(message)

    def __inner_fit(
        self,
        X: pd.DataFrame | pd.Series | np.ndarray,
        y: pd.DataFrame | pd.Series | np.ndarray | list | None,
        eval_set: list[tuple] | None,
        progress_bar: ProgressBar | None,
        start_time: int,
        *,
        exclude_features_sources: list[str] | None = None,
        exclude_features: list[str] | None = None,
        calculate_metrics: bool | None,
        scoring: Callable | str | None,
        estimator: Any | None,
        stability_threshold: float,
        stability_agg_func: str,
        remove_outliers_calc_metrics: bool | None,
        auto_fe_parameters: AutoFEParameters,
        progress_callback: Callable[[SearchProgress], Any] | None = None,
        search_id_callback: Callable[[str], Any] | None = None,
    ):
        self._search_task = None
        self.warning_counter.reset()
        self.df_with_original_index = None
        self._fit_match_search_keys = None
        self.__cached_sampled_datasets = dict()
        self.metrics = None
        self.metrics_raw = None
        self.metrics_metric_name = None
        self.report_html = None
        self.fit_columns_renaming = None
        self.fit_dropped_features = set()
        self.fit_generated_features = []
        self.psi_values = None
        self.unstable_features = set()
        self.add_info = AddInfo()

        validated_X, validated_y, validated_eval_set = self._validate_train_eval(X, y, eval_set)

        is_demo_dataset = hash_input(validated_X, validated_y, validated_eval_set) in DEMO_DATASET_HASHES
        if is_demo_dataset:
            msg = self.bundle.get("demo_dataset_info")
            self.logger.info(msg)
            if not self.__is_registered:
                print(msg)

        if self.generate_features is not None and len(self.generate_features) > 0:
            x_columns = list(validated_X.columns)
            checked_generate_features = []
            for gen_feature in self.generate_features:
                if gen_feature not in x_columns:
                    msg = self.bundle.get("missing_generate_feature").format(gen_feature, x_columns)
                    self.__log_warning(msg)
                else:
                    checked_generate_features.append(gen_feature)
            self.generate_features = checked_generate_features
            self.runtime_parameters.properties["generate_features"] = ",".join(self.generate_features)

        if self.columns_for_online_api is not None and len(self.columns_for_online_api) > 0:
            for column in self.columns_for_online_api:
                if column not in validated_X.columns:
                    raise ValidationError(self.bundle.get("missing_column_for_online_api").format(column))

        if self.id_columns is not None:
            for id_column in self.id_columns:
                if id_column not in validated_X.columns:
                    raise ValidationError(
                        self.bundle.get("missing_id_column").format(id_column, list(validated_X.columns))
                    )

        validate_scoring_argument(scoring)

        self._validate_baseline_score(validated_X, validated_eval_set)

        self.__log_debug_information(
            validated_X,
            validated_y,
            validated_eval_set,
            exclude_features_sources=exclude_features_sources,
            exclude_features=exclude_features,
            calculate_metrics=calculate_metrics,
            scoring=scoring,
            estimator=estimator,
            remove_outliers_calc_metrics=remove_outliers_calc_metrics,
        )

        df = self.__combine_train_and_eval_sets(validated_X, validated_y, validated_eval_set)

        self.fit_search_keys = self.search_keys.copy()
        df = self.__handle_index_search_keys(df, self.fit_search_keys)
        self.fit_search_keys = self.__prepare_search_keys(df, self.fit_search_keys, is_demo_dataset)

        df = self._validate_OOT(df, self.fit_search_keys)

        maybe_date_column = SearchKey.find_key(self.fit_search_keys, [SearchKey.DATE, SearchKey.DATETIME])
        has_date = maybe_date_column is not None and maybe_date_column in validated_X.columns

        self.model_task_type = self.model_task_type or define_task(validated_y, has_date, self.logger)

        if EVAL_SET_INDEX in df.columns:
            only_train_df = df.query(f"{EVAL_SET_INDEX} == 0")
            only_train_df = only_train_df.drop(columns=[EVAL_SET_INDEX])
        else:
            only_train_df = df

        self.imbalanced = is_imbalanced(
            only_train_df, self.model_task_type, self.sample_config, self.bundle, self.__log_warning
        )
        # Always include eval sets (including OOT) in fit to send them to the server
        # if self.imbalanced:
        #     # Exclude eval sets from fit because they will be transformed before metrics calculation
        #     df = only_train_df

        self.id_columns_encoder = OrdinalEncoder().fit(df[self.id_columns or []])

        self._validate_binary_observations(validated_y, self.model_task_type)

        self.runtime_parameters = get_runtime_params_custom_loss(
            self.loss, self.model_task_type, self.runtime_parameters, self.logger
        )

        df = self.__correct_target(df)

        if DEFAULT_INDEX in df.columns:
            msg = self.bundle.get("unsupported_index_column")
            self.logger.warning(msg)
            print(msg)
            self.fit_dropped_features.add(DEFAULT_INDEX)
            df.drop(columns=DEFAULT_INDEX, inplace=True)

        df = self.__add_country_code(df, self.fit_search_keys)

        self.fit_generated_features = []

        if has_date:
            converter = DateTimeConverter(
                maybe_date_column,
                self.date_format,
                self.logger,
                bundle=self.bundle,
                generate_cyclical_features=self.generate_search_key_features,
            )
            df = converter.convert(df, keep_time=True)
            if converter.has_old_dates:
                self.__log_warning(self.bundle.get("dataset_drop_old_dates"))
            self.logger.info(f"Date column after convertion: {df[maybe_date_column]}")
            self.fit_generated_features.extend(converter.generated_features)
        else:
            self.logger.info("Input dataset hasn't date column")
            # TODO remove when this logic will be implemented on the back
            if self.__should_add_date_column():
                df = self._add_current_date_as_key(df, self.fit_search_keys, self.bundle)
            else:
                self.__validate_ts_cv_requires_date()

        email_columns = SearchKey.find_all_keys(self.fit_search_keys, SearchKey.EMAIL)
        if email_columns and self.generate_search_key_features:
            generator = EmailDomainGenerator(email_columns)
            df = generator.generate(df)
            self.fit_generated_features.extend(generator.generated_features)

        # Checks that need validated date
        try:
            if not is_dates_distribution_valid(df, self.fit_search_keys):
                self.__log_warning(bundle.get("x_unstable_by_date"))
        except Exception:
            self.logger.exception("Failed to check dates distribution validity")

        self.__adjust_cv(df)

        if (
            is_numeric_dtype(df[self.TARGET_NAME])
            and self.model_task_type in [ModelTaskType.BINARY, ModelTaskType.MULTICLASS]
            and has_date
            and (self.cv is None or not self.cv.is_time_series())
        ):
            self._validate_PSI(df.sort_values(by=maybe_date_column))

        normalizer = Normalizer(self.bundle, self.logger)
        df, self.fit_search_keys, self.fit_generated_features = normalizer.normalize(
            df, self.fit_search_keys, self.fit_generated_features
        )
        self.fit_columns_renaming = normalizer.columns_renaming
        self.add_info.columns_renaming = normalizer.columns_renaming
        self.add_info.true_one_hot_groups = normalizer.true_one_hot_groups
        self.add_info.pseudo_one_hot_groups = normalizer.pseudo_one_hot_groups
        if normalizer.removed_datetime_features:
            self.fit_dropped_features.update(normalizer.removed_datetime_features)
            original_removed_datetime_features = [
                self.fit_columns_renaming.get(f, f) for f in normalizer.removed_datetime_features
            ]
            self.__log_warning(self.bundle.get("dataset_date_features").format(original_removed_datetime_features))

        non_feature_columns = [
            self.TARGET_NAME,
            EVAL_SET_INDEX,
        ] + list(self.fit_search_keys.keys())
        if DateTimeConverter.DATETIME_COL in df.columns:
            non_feature_columns.append(DateTimeConverter.DATETIME_COL)

        features_columns = [c for c in df.columns if c not in non_feature_columns]

        features_to_drop, feature_validator_warnings = FeaturesValidator(self.logger).validate(
            df,
            features_columns,
            self.generate_features,
            self.fit_columns_renaming,
        )
        if feature_validator_warnings:
            for warning in feature_validator_warnings:
                self.__log_warning(warning)
        self.fit_dropped_features.update(features_to_drop)
        df = df.drop(columns=features_to_drop)

        self.fit_generated_features = [f for f in self.fit_generated_features if f not in self.fit_dropped_features]

        # Group columns should have normalized names
        if self.runtime_parameters.properties.get("cv_params.group_columns") is not None:
            original_to_hash = {v: k for k, v in self.fit_columns_renaming.items()}
            self.runtime_parameters.properties["cv_params.group_columns"] = ",".join(
                [
                    original_to_hash.get(c, c)
                    for c in self.runtime_parameters.properties["cv_params.group_columns"].split(",")
                ]
            )

        if self.id_columns is not None and self.cv is not None and self.cv.is_time_series():
            id_columns = self.__get_renamed_id_columns()
            if id_columns:
                self.fit_search_keys.update(
                    {col: SearchKey.CUSTOM_KEY for col in id_columns if col not in self.fit_search_keys}
                )
                self.search_keys.update(
                    {col: SearchKey.CUSTOM_KEY for col in self.id_columns if col not in self.search_keys}
                )
                self.runtime_parameters.properties["id_columns"] = ",".join(id_columns)

        df, fintech_warnings = remove_fintech_duplicates(
            df, self.fit_search_keys, date_format=self.date_format, logger=self.logger, bundle=self.bundle
        )
        if fintech_warnings:
            for fintech_warning in fintech_warnings:
                self.__log_warning(fintech_warning)
        df, full_duplicates_warning = clean_full_duplicates(df, logger=self.logger, bundle=self.bundle)
        if full_duplicates_warning:
            if len(df) == 0:
                raise ValidationError(full_duplicates_warning)
            else:
                self.__log_warning(full_duplicates_warning)

        # Check if OOT eval set still more than 1000 rows
        if EVAL_SET_INDEX in df.columns:
            for eval_set_index in df[EVAL_SET_INDEX].unique():
                if eval_set_index == 0:
                    continue
                eval_set_df = df[df[EVAL_SET_INDEX] == eval_set_index]
                if np.all(pd.isna(eval_set_df[TARGET])) and len(eval_set_df) < 1000:
                    self.__log_warning(self.bundle.get("oot_eval_set_too_small_after_dedup").format(eval_set_index + 1))

        # Explode multiple search keys
        df = self._add_fit_system_record_id(
            df,
            self.fit_search_keys,
            ENTITY_SYSTEM_RECORD_ID,
            TARGET,
            self.fit_columns_renaming,
            self.id_columns,
            self.cv,
            self.model_task_type,
            self.logger,
            self.bundle,
        )

        # TODO check that this is correct for enrichment
        self.df_with_original_index = df.copy()
        # Search keys at this point are pre-explode; transform hashes the same grain.
        self._fit_match_search_keys = dict(self.fit_search_keys)
        # TODO check maybe need to drop _time column from df_with_original_index

        df, unnest_search_keys = self._explode_multiple_search_keys(df, self.fit_search_keys, self.fit_columns_renaming)
        # Convert EMAIL to HEM etc after unnesting to do it only with one column
        df = self.__convert_unnestable_keys(df, unnest_search_keys)

        # refresh features columns
        non_feature_columns = [
            self.TARGET_NAME,
            EVAL_SET_INDEX,
            ENTITY_SYSTEM_RECORD_ID,
            SEARCH_KEY_UNNEST,
        ] + list(self.fit_search_keys.keys())
        if DateTimeConverter.DATETIME_COL in df.columns:
            non_feature_columns.append(DateTimeConverter.DATETIME_COL)

        features_columns = [c for c in df.columns if c not in non_feature_columns]

        # find date features
        date_features = []
        for col in features_columns:
            if DateTimeConverter(col).is_datetime(df):
                df[col] = DateTimeConverter(col).to_date_string(df)
                date_features.append(col)

        meaning_types = {
            **{col: key.value for col, key in self.fit_search_keys.items()},
            **{
                str(c): FileColumnMeaningType.FEATURE
                for c in df.columns
                if c not in non_feature_columns and c not in date_features and c not in self.fit_generated_features
            },
        }
        meaning_types.update({col: FileColumnMeaningType.GENERATED_FEATURE for col in self.fit_generated_features})
        meaning_types.update({col: FileColumnMeaningType.DATE_FEATURE for col in date_features})
        meaning_types[self.TARGET_NAME] = FileColumnMeaningType.TARGET
        meaning_types[ENTITY_SYSTEM_RECORD_ID] = FileColumnMeaningType.ENTITY_SYSTEM_RECORD_ID
        if SEARCH_KEY_UNNEST in df.columns:
            meaning_types[SEARCH_KEY_UNNEST] = FileColumnMeaningType.UNNEST_KEY
        if eval_set is not None and len(eval_set) > 0:
            meaning_types[EVAL_SET_INDEX] = FileColumnMeaningType.EVAL_SET_INDEX

        df = self._add_fit_system_record_id(
            df,
            self.fit_search_keys,
            SYSTEM_RECORD_ID,
            TARGET,
            self.fit_columns_renaming,
            self.id_columns,
            self.cv,
            self.model_task_type,
            self.logger,
            self.bundle,
        )

        if DateTimeConverter.DATETIME_COL in df.columns:
            df = df.drop(columns=DateTimeConverter.DATETIME_COL)

        meaning_types[SYSTEM_RECORD_ID] = FileColumnMeaningType.SYSTEM_RECORD_ID

        df = df.reset_index(drop=True).sort_values(by=SYSTEM_RECORD_ID).reset_index(drop=True)

        combined_search_keys = combine_search_keys(self.fit_search_keys.keys())

        runtime_parameters = self._get_copy_of_runtime_parameters()

        # Force downsampling to 7000 for API features generation
        force_downsampling = self.__use_force_downsampling(df)
        if force_downsampling:
            runtime_parameters.properties["fast_fit"] = True

        dataset = Dataset(
            "tds_" + str(uuid.uuid4()),
            df=df,
            meaning_types=meaning_types,
            search_keys=combined_search_keys,
            unnest_search_keys=unnest_search_keys,
            model_task_type=self.model_task_type,
            cv_type=self.cv,
            id_columns=self.__get_renamed_id_columns(),
            is_imbalanced=self.imbalanced,
            dropped_columns=[self.fit_columns_renaming.get(f, f) for f in self.fit_dropped_features],
            autodetected_search_keys=self.autodetected_search_keys,
            date_column=self._get_date_column(self.fit_search_keys),
            date_format=self.date_format,
            random_state=self.random_state,
            rest_client=self.rest_client,
            logger=self.logger,
            bundle=self.bundle,
            warning_callback=self.__log_warning,
            sample_config=self.sample_config,
            add_info=self.add_info,
        )
        dataset.columns_renaming = self.fit_columns_renaming

        self.passed_features = [
            column
            for column, meaning_type in meaning_types.items()
            if meaning_type
            in [
                FileColumnMeaningType.FEATURE,
                FileColumnMeaningType.DATE_FEATURE,
                FileColumnMeaningType.GENERATED_FEATURE,
            ]
        ]

        self._search_task = dataset.search(
            trace_id=self._get_trace_id(),
            progress_bar=progress_bar,
            start_time=start_time,
            progress_callback=progress_callback,
            extract_features=True,
            runtime_parameters=runtime_parameters,
            exclude_features_sources=exclude_features_sources,
            exclude_features=exclude_features,
            force_downsampling=force_downsampling,
            auto_fe_parameters=auto_fe_parameters,
        )

        with MDC(search_id=self._search_task.search_task_id):

            if search_id_callback is not None:
                search_id_callback(self._search_task.search_task_id)

            print(self.bundle.get("polling_search_task").format(self._search_task.search_task_id))
            if not self.__is_registered:
                print(self.bundle.get("polling_unregister_information"))

            progress = self.get_progress()
            prev_progress = None
            progress.recalculate_eta(time.time() - start_time)
            if progress_bar is not None:
                progress_bar.progress = progress.to_progress_bar()
            if progress_callback is not None:
                progress_callback(progress)
            poll_period_seconds = 1
            try:
                while progress.stage != ProgressStage.GENERATING_REPORT.value:
                    if prev_progress is None or prev_progress.percent != progress.percent:
                        progress.recalculate_eta(time.time() - start_time)
                    else:
                        progress.update_eta(prev_progress.eta - poll_period_seconds)
                    prev_progress = progress
                    if progress_bar is not None:
                        progress_bar.progress = progress.to_progress_bar()
                    if progress_callback is not None:
                        progress_callback(progress)
                    if progress.stage == ProgressStage.FAILED.value:
                        self.logger.error(
                            f"Search {self._search_task.search_task_id} failed with error {progress.error}"
                            f" and message {progress.error_message}"
                        )
                        raise RuntimeError(self.bundle.get("search_task_failed_status"))
                    time.sleep(poll_period_seconds)
                    progress = self.get_progress()
            except KeyboardInterrupt as e:
                print(self.bundle.get("search_stopping"))
                self.rest_client.stop_search_task_v2(self._get_trace_id(), self._search_task.search_task_id)
                self.logger.warning(f"Search {self._search_task.search_task_id} stopped by user")
                self._search_task = None
                print(self.bundle.get("search_stopped"))
                raise e

            self._search_task.poll_result(self._get_trace_id(), quiet=True)
            self.__persist_transform_match_hashes()
            self.search_duration_seconds = time.time() - start_time

            seconds_left = time.time() - start_time
            progress = SearchProgress(97.0, ProgressStage.GENERATING_REPORT, seconds_left)
            if progress_bar is not None:
                progress_bar.progress = progress.to_progress_bar()
            if progress_callback is not None:
                progress_callback(progress)

            zero_hit_search_keys = self._search_task.get_zero_hit_rate_search_keys()
            if zero_hit_search_keys:
                self.logger.warning(
                    f"Intersections with this search keys are empty for all datasets: {zero_hit_search_keys}"
                )
                zero_hit_columns = self.get_columns_by_search_keys(zero_hit_search_keys)
                if zero_hit_columns:
                    msg = self.bundle.get("features_info_zero_hit_rate_search_keys").format(zero_hit_columns)
                    self.__log_warning(msg, show_support_link=True)

            if (
                self._search_task.unused_features_for_generation is not None
                and len(self._search_task.unused_features_for_generation) > 0
            ):
                unused_features_for_generation = [
                    dataset.columns_renaming.get(col) or col for col in self._search_task.unused_features_for_generation
                ]
                msg = self.bundle.get("features_not_generated").format(unused_features_for_generation)
                self.__log_warning(msg)

            self.__prepare_feature_importances(df)

            self._select_features_by_psi(
                X=X,
                y=y,
                eval_set=eval_set,
                stability_threshold=stability_threshold,
                stability_agg_func=stability_agg_func,
                cv=self.cv,
                estimator=estimator,
                exclude_features_sources=exclude_features_sources,
                exclude_features=exclude_features,
                progress_bar=progress_bar,
                progress_callback=progress_callback,
            )

            self.__prepare_feature_importances(df)

            self.__show_selected_features()

            if self._has_paid_features(exclude_features_sources, exclude_features):
                if calculate_metrics is not None and calculate_metrics:
                    msg = self.bundle.get("metrics_with_paid_features")
                    self.logger.warning(msg)
                    self.__display_support_link(msg)
            else:
                if (scoring is not None or estimator is not None) and calculate_metrics is None:
                    calculate_metrics = True

                if calculate_metrics is None:
                    if len(validated_X) < self.CALCULATE_METRICS_MIN_THRESHOLD or any(
                        [len(eval_X) < self.CALCULATE_METRICS_MIN_THRESHOLD for eval_X, _ in validated_eval_set]
                    ):
                        msg = self.bundle.get("too_small_for_metrics")
                        self.logger.warning(msg)
                        calculate_metrics = False
                    elif len(dataset) * len(dataset.columns) > self.CALCULATE_METRICS_THRESHOLD:
                        self.logger.warning("Too big dataset for automatic metrics calculation")
                        calculate_metrics = False
                    else:
                        calculate_metrics = True

                del df, validated_X, validated_y, dataset
                gc.collect()

                if calculate_metrics:
                    try:
                        self.__show_metrics(
                            scoring,
                            estimator,
                            remove_outliers_calc_metrics,
                            progress_bar,
                            progress_callback,
                        )
                    except Exception:
                        self.report_button_handle = self.__show_report_button(
                            display_id=f"report_button_{uuid.uuid4()}"
                        )
                        raise

            self.report_button_handle = self.__show_report_button(display_id=f"report_button_{uuid.uuid4()}")

            if not self.warning_counter.has_warnings():
                self.__display_support_link(self.bundle.get("all_ok_community_invite"))

    def __convert_unnestable_keys(self, df: pd.DataFrame, unnest_search_keys: dict[str, str]):
        email_column = self._get_email_column(self.fit_search_keys)
        hem_column = self._get_hem_column(self.fit_search_keys)
        if email_column:
            converter = EmailSearchKeyConverter(
                email_column,
                hem_column,
                self.fit_search_keys,
                self.fit_columns_renaming,
                list(unnest_search_keys.keys()),
                self.bundle,
                self.logger,
            )
            df = converter.convert(df)

        ip_column = self._get_ip_column(self.fit_search_keys)
        if ip_column:
            converter = IpSearchKeyConverter(
                ip_column,
                self.fit_search_keys,
                self.fit_columns_renaming,
                list(unnest_search_keys.keys()),
                self.bundle,
                self.logger,
            )
            df = converter.convert(df)

        return df

    def __should_add_date_column(self):
        return self.add_date_if_missing

    def __validate_ts_cv_requires_date(self):
        if self.cv is not None and self.cv.is_time_series():
            raise ValidationError(self.bundle.get("ts_cv_without_date"))

    def __get_renamed_id_columns(self, renaming: dict[str, str] | None = None):
        renaming = renaming or self.fit_columns_renaming
        reverse_renaming = {v: k for k, v in renaming.items()}
        return None if self.id_columns is None else [reverse_renaming.get(c) or c for c in self.id_columns]

    def __adjust_cv(self, df: pd.DataFrame):
        if self.cv is None:
            date_column = SearchKey.find_key(self.fit_search_keys, [SearchKey.DATE, SearchKey.DATETIME])
            # Check Multivariate time series
            if (
                date_column
                and self.model_task_type == ModelTaskType.REGRESSION
                and len({SearchKey.PHONE, SearchKey.EMAIL, SearchKey.HEM}.intersection(self.fit_search_keys.values()))
                == 0
                and is_blocked_time_series(df, date_column, list(self.fit_search_keys.keys()) + [TARGET])
            ):
                msg = self.bundle.get("multivariate_timeseries_detected")
                self.__override_cv(CVType.blocked_time_series, msg, print_warning=False)
            elif self.model_task_type != ModelTaskType.REGRESSION:
                msg = self.bundle.get("group_k_fold_in_classification")
                self.__override_cv(CVType.group_k_fold, msg, print_warning=self.cv is not None)

        if self.cv == CVType.group_k_fold:
            group_columns = self._get_group_columns(df, self.fit_search_keys)
            self.runtime_parameters.properties["cv_params.group_columns"] = ",".join(group_columns)
            self.runtime_parameters.properties["cv_params.shuffle_kfold"] = "True"

    def __override_cv(self, cv: CVType, msg: str, print_warning: bool = True):
        if print_warning:
            print(msg)
        self.logger.warning(msg)
        self.cv = cv
        self.runtime_parameters.properties["cv_type"] = self.cv.name

    def get_columns_by_search_keys(self, keys: list[str]):
        if "HEM" in keys:
            keys.append("EMAIL")
        if "DATE" in keys:
            keys.append("DATETIME")
        autodetected_search_keys = self.autodetected_search_keys or {}
        search_keys_with_autodetection = {**self.search_keys, **autodetected_search_keys}
        return [c for c, v in search_keys_with_autodetection.items() if v.value.value in keys]

    def _validate_train_eval(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
        eval_set: list[tuple[pd.DataFrame, pd.Series]] | None = None,
        is_transform: bool = False,
    ) -> tuple[pd.DataFrame, pd.Series, list[tuple[pd.DataFrame, pd.Series]]] | None:
        validated_X = self._validate_X(X, is_transform)
        validated_y = self._validate_y(validated_X, y, enforce_y=not is_transform)
        validated_eval_set = self._validate_eval_set(validated_X, eval_set)
        return validated_X, validated_y, validated_eval_set

    def _encode_id_columns(
        self,
        X: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, list[Any]]]:
        unknown_dict = {}

        if self.id_columns and self.id_columns_encoder is not None:
            encoding_id_columns = [c for c in self.id_columns if c in X.columns]
            if len(encoding_id_columns) > 0:
                self.logger.info(f"Convert id columns to int: {encoding_id_columns}")
                encoded = self.id_columns_encoder.transform(X[encoding_id_columns])
                for i, c in enumerate(encoding_id_columns):
                    unknown_values = X[encoded[:, i] == -1][c].unique().tolist()
                    if len(unknown_values) > 0:
                        unknown_dict[c] = unknown_values
                X[encoding_id_columns] = encoded
                X = X.loc[(X[encoding_id_columns] != -1).all(axis=1)]

                if len(unknown_dict) > 0:
                    self.logger.warning(f"Unknown values in id columns: {unknown_dict}")

        return X, unknown_dict

    def _decode_id_columns(self, X: pd.DataFrame):
        if self.id_columns and self.id_columns_encoder is not None:
            decoding_id_columns = [c for c in self.id_columns if c in X.columns]
            if len(decoding_id_columns) > 0:
                decoded = self.id_columns_encoder.inverse_transform(X[self.id_columns])
                X[self.id_columns] = decoded

        return X

    def _validate_X(self, X, is_transform=False) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            if isinstance(X.columns, pd.MultiIndex) or isinstance(X.index, pd.MultiIndex):
                raise ValidationError(self.bundle.get("x_multiindex_unsupported"))
            validated_X = X.copy()
        elif isinstance(X, pd.Series):
            validated_X = X.to_frame()
        elif isinstance(X, (list, np.ndarray)):
            validated_X = pd.DataFrame(X)
            renaming = {c: str(c) for c in validated_X.columns}
            validated_X = validated_X.rename(columns=renaming)
        else:
            raise ValidationError(self.bundle.get("unsupported_x_type").format(type(X)))

        if _num_samples(X) == 0:
            raise ValidationError(self.bundle.get("x_is_empty"))

        if len(set(validated_X.columns)) != len(validated_X.columns):
            raise ValidationError(self.bundle.get("x_contains_dup_columns"))
        if not is_transform and not validated_X.index.is_unique:
            raise ValidationError(self.bundle.get("x_non_unique_index"))

        if self.exclude_columns is not None:
            validated_X = validated_X.drop(columns=self.exclude_columns, errors="ignore")

        if self.baseline_score_column:
            validated_X[self.baseline_score_column] = validated_X[self.baseline_score_column].astype(
                "float64", errors="ignore"
            )

        if TARGET in validated_X.columns:
            raise ValidationError(self.bundle.get("x_contains_reserved_column_name").format(TARGET))
        if not is_transform and EVAL_SET_INDEX in validated_X.columns:
            raise ValidationError(self.bundle.get("x_contains_reserved_column_name").format(EVAL_SET_INDEX))
        if SYSTEM_RECORD_ID in validated_X.columns:
            raise ValidationError(self.bundle.get("x_contains_reserved_column_name").format(SYSTEM_RECORD_ID))
        if ENTITY_SYSTEM_RECORD_ID in validated_X.columns:
            raise ValidationError(self.bundle.get("x_contains_reserved_column_name").format(ENTITY_SYSTEM_RECORD_ID))

        return validated_X

    def _validate_y(self, X: pd.DataFrame, y, enforce_y: bool = True) -> pd.Series | None:
        if y is None and not enforce_y:
            return None
        if (
            not isinstance(y, pd.Series)
            and not isinstance(y, pd.DataFrame)
            and not isinstance(y, np.ndarray)
            and not isinstance(y, list)
        ):
            raise ValidationError(self.bundle.get("unsupported_y_type").format(type(y)))

        if _num_samples(y) == 0:
            raise ValidationError(self.bundle.get("y_is_empty"))

        if _num_samples(X) != _num_samples(y):
            raise ValidationError(self.bundle.get("x_and_y_diff_size").format(_num_samples(X), _num_samples(y)))

        if isinstance(y, pd.DataFrame):
            if len(y.columns) != 1:
                raise ValidationError(self.bundle.get("y_invalid_dimension_dataframe"))
            if isinstance(y.columns, pd.MultiIndex) or isinstance(y.index, pd.MultiIndex):
                raise ValidationError(self.bundle.get("y_multiindex_unsupported"))
            y = y[y.columns[0]]

        if isinstance(y, pd.Series):
            if (y.index != X.index).any():
                raise ValidationError(self.bundle.get("x_and_y_diff_index"))
            validated_y = y.copy()
            validated_y.rename(TARGET, inplace=True)
        elif isinstance(y, np.ndarray):
            if y.ndim != 1:
                raise ValidationError(self.bundle.get("y_invalid_dimension_array"))
            Xy = X.copy()
            Xy[TARGET] = y
            validated_y = Xy[TARGET].copy()
        else:
            Xy = X.copy()
            Xy[TARGET] = y
            validated_y = Xy[TARGET].copy()

        y_nunique = validated_y.nunique()
        if y_nunique < 2:
            raise ValidationError(self.bundle.get("y_is_constant"))

        if self.model_task_type == ModelTaskType.BINARY and y_nunique != 2:
            raise ValidationError(self.bundle.get("binary_target_unique_count_not_2").format(y_nunique))

        return validated_y

    def _validate_eval_set(
        self,
        X: pd.DataFrame,
        eval_set: list[tuple[pd.DataFrame, pd.Series]] | None,
    ) -> list[tuple[pd.DataFrame, pd.Series]] | None:
        if eval_set is None:
            return None
        validated_eval_set = []
        for _, eval_pair in enumerate(eval_set):
            validated_pair = self._validate_eval_set_pair(X, eval_pair)
            validated_eval_set.append(validated_pair)

        return validated_eval_set

    def _validate_OOT(self, df: pd.DataFrame, search_keys: dict[str, SearchKey]) -> pd.DataFrame:
        if EVAL_SET_INDEX not in df.columns:
            return df

        for eval_set_index in df[EVAL_SET_INDEX].unique():
            if eval_set_index == 0:
                continue
            eval_df = df[df[EVAL_SET_INDEX] == eval_set_index]
            date_col = self._get_date_column(search_keys)
            has_date = date_col is not None and date_col in eval_df.columns
            if eval_df[TARGET].isna().all():
                # OOT eval set - warn but don't remove
                if not has_date:
                    msg = self.bundle.get("oot_without_date_not_supported").format(eval_set_index)
                    self.__log_warning(msg)
                    # OOT without date will be included in server upload but not used for stability check
                elif self.columns_for_online_api:
                    msg = self.bundle.get("oot_with_online_sources_not_supported").format(eval_set_index)
                    self.__log_warning(msg)
                    # OOT with online sources is still removed as it's not supported
                    df = df[df[EVAL_SET_INDEX] != eval_set_index]
        return df

    def _validate_eval_set_pair(self, X: pd.DataFrame, eval_pair: tuple) -> tuple[pd.DataFrame, pd.Series]:
        if len(eval_pair) != 2:
            raise ValidationError(self.bundle.get("eval_set_invalid_tuple_size").format(len(eval_pair)))
        eval_X, eval_y = eval_pair

        if _num_samples(eval_X) == 0:
            raise ValidationError(self.bundle.get("eval_x_is_empty"))
        if _num_samples(eval_y) == 0:
            raise ValidationError(self.bundle.get("eval_y_is_empty"))

        if isinstance(eval_X, pd.DataFrame):
            if isinstance(eval_X.columns, pd.MultiIndex) or isinstance(eval_X.index, pd.MultiIndex):
                raise ValidationError(self.bundle.get("eval_x_multiindex_unsupported"))
            validated_eval_X = eval_X.copy()
        elif isinstance(eval_X, pd.Series):
            validated_eval_X = eval_X.to_frame()
        elif isinstance(eval_X, (list, np.ndarray)):
            validated_eval_X = pd.DataFrame(eval_X)
            renaming = {c: str(c) for c in validated_eval_X.columns}
            validated_eval_X = validated_eval_X.rename(columns=renaming)
        else:
            raise ValidationError(self.bundle.get("unsupported_x_type_eval_set").format(type(eval_X)))

        if not validated_eval_X.index.is_unique:
            raise ValidationError(self.bundle.get("x_non_unique_index_eval_set"))

        if self.exclude_columns is not None:
            validated_eval_X = validated_eval_X.drop(columns=self.exclude_columns, errors="ignore")

        if self.baseline_score_column:
            validated_eval_X[self.baseline_score_column] = validated_eval_X[self.baseline_score_column].astype(
                "float64", errors="ignore"
            )

        if validated_eval_X.columns.to_list() != X.columns.to_list():
            if set(validated_eval_X.columns.to_list()) == set(X.columns.to_list()):
                validated_eval_X = validated_eval_X[X.columns.to_list()]
            else:
                self.logger.warning(
                    f"X columns: {X.columns.to_list()}, Eval set columns: {validated_eval_X.columns.to_list()}"
                )
                raise ValidationError(self.bundle.get("eval_x_and_x_diff_shape"))

        if any(validated_eval_X.dtypes != X.dtypes):
            x_types = X.dtypes
            eval_types = validated_eval_X.dtypes
            # Find columns with different types
            diff_cols = [
                (col, x_types[col], eval_types[col]) for col in x_types.index if x_types[col] != eval_types[col]
            ]
            diff_col_names = [col for col, _, _ in diff_cols]
            # print columns with different types
            print("Columns with different types:")
            for col, x_type, eval_type in diff_cols:
                print("-" * 50)
                print(f"Column: {col}")
                print(f"X type:        {x_type}")
                print(f"Eval_set type: {eval_type}")
            raise ValidationError(self.bundle.get("eval_x_and_x_diff_dtypes").format(diff_col_names))

        if _num_samples(validated_eval_X) != _num_samples(eval_y):
            raise ValidationError(
                self.bundle.get("x_and_y_diff_size_eval_set").format(
                    _num_samples(validated_eval_X), _num_samples(eval_y)
                )
            )

        if isinstance(eval_y, pd.DataFrame):
            if len(eval_y.columns) != 1:
                raise ValidationError(self.bundle.get("y_invalid_dimension_dataframe_eval_set"))
            if isinstance(eval_y.columns, pd.MultiIndex) or isinstance(eval_y.index, pd.MultiIndex):
                raise ValidationError(self.bundle.get("eval_y_multiindex_unsupported"))
            eval_y = eval_y[eval_y.columns[0]]

        if isinstance(eval_y, pd.Series):
            if (eval_y.index != validated_eval_X.index).any():
                raise ValidationError(self.bundle.get("x_and_y_diff_index_eval_set"))
            validated_eval_y = eval_y.copy()
            validated_eval_y.rename(TARGET, inplace=True)
        elif isinstance(eval_y, np.ndarray):
            if eval_y.ndim != 1:
                raise ValidationError(self.bundle.get("y_invalid_dimension_array_eval_set"))
            Xy = validated_eval_X.copy()
            Xy[TARGET] = eval_y
            validated_eval_y = Xy[TARGET].copy()
        elif isinstance(eval_y, list):
            Xy = validated_eval_X.copy()
            Xy[TARGET] = eval_y
            validated_eval_y = Xy[TARGET].copy()
        else:
            raise ValidationError(self.bundle.get("unsupported_y_type_eval_set").format(type(eval_y)))

        eval_y_nunique = validated_eval_y.nunique()
        is_oot = validated_eval_y.isna().all()
        if not is_oot and eval_y_nunique < 2:
            raise ValidationError(self.bundle.get("y_is_constant_eval_set"))

        if not is_oot and self.model_task_type == ModelTaskType.BINARY and eval_y_nunique != 2:
            raise ValidationError(self.bundle.get("binary_target_eval_unique_count_not_2").format(eval_y_nunique))

        if not is_oot:
            # Check for duplicates between train and eval sets by comparing all values
            train_eval_intersection = pd.merge(X, validated_eval_X, how="inner")
            if len(train_eval_intersection) > 0:
                raise ValidationError(self.bundle.get("eval_x_has_train_samples"))

        return validated_eval_X, validated_eval_y

    def _validate_baseline_score(self, X: pd.DataFrame, eval_set: list[tuple] | None):
        if self.baseline_score_column is not None:
            if self.baseline_score_column not in X.columns:
                raise ValidationError(
                    self.bundle.get("baseline_score_column_not_exists").format(self.baseline_score_column)
                )
            if X[self.baseline_score_column].isna().any():
                raise ValidationError(self.bundle.get("baseline_score_column_has_na"))
            if eval_set is not None:
                if isinstance(eval_set, tuple):
                    eval_set = [eval_set]
                for eval in eval_set:
                    is_oot = np.all(pd.isna(eval[1]))
                    if not is_oot:
                        if self.baseline_score_column not in eval[0].columns:
                            raise ValidationError(self.bundle.get("baseline_score_column_not_exists"))
                        if eval[0][self.baseline_score_column].isna().any():
                            raise ValidationError(self.bundle.get("baseline_score_column_has_na"))

    @staticmethod
    def _sample_X_and_y(X: pd.DataFrame, y: pd.Series, enriched_X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        Xy = pd.concat([X, y], axis=1)
        Xy = pd.merge(Xy, enriched_X, left_index=True, right_index=True, how="inner", suffixes=("", "enriched"))
        return Xy[X.columns].copy(), Xy[TARGET].copy()

    @staticmethod
    def _sort_by_system_record_id(X: pd.DataFrame, y: pd.Series, cv: CVType | None) -> tuple[pd.DataFrame, pd.Series]:
        if cv not in [CVType.time_series, CVType.blocked_time_series]:
            record_id_column = ENTITY_SYSTEM_RECORD_ID if ENTITY_SYSTEM_RECORD_ID in X else SYSTEM_RECORD_ID
            Xy = X.copy()
            Xy[TARGET] = y
            Xy = Xy.sort_values(by=record_id_column).reset_index(drop=True)
            X = Xy.drop(columns=TARGET)
            y = Xy[TARGET].copy()

        if DateTimeConverter.DATETIME_COL in X.columns:
            X.drop(columns=DateTimeConverter.DATETIME_COL, inplace=True)

        return X, y

    # Deprecated
    @staticmethod
    def _sort_by_keys(
        X: pd.DataFrame, y: pd.Series, search_keys: dict[str, SearchKey], cv: CVType | None
    ) -> tuple[pd.DataFrame, pd.Series]:
        if cv not in [CVType.time_series, CVType.blocked_time_series]:
            if DateTimeConverter.DATETIME_COL in X.columns:
                date_column = DateTimeConverter.DATETIME_COL
            else:
                date_column = FeaturesEnricher._get_date_column(search_keys)
            sort_columns = [date_column] if date_column is not None else []

            # Xy = pd.concat([X, y], axis=1)
            Xy = X.copy()
            Xy[TARGET] = y

            other_search_keys = sorted([sk for sk in search_keys.keys() if sk != date_column and sk in Xy.columns])
            search_keys_hash = "search_keys_hash"

            if len(other_search_keys) > 0:
                sort_columns.append(search_keys_hash)
                Xy[search_keys_hash] = pd.util.hash_pandas_object(Xy[sorted(other_search_keys)], index=False)

            if len(sort_columns) > 0:
                Xy = Xy.sort_values(by=sort_columns).reset_index(drop=True)
            else:
                Xy = Xy.sort_index()

            drop_columns = [TARGET]
            if search_keys_hash in Xy.columns:
                drop_columns.append(search_keys_hash)
            X = Xy.drop(columns=drop_columns)

            y = Xy[TARGET].copy()

        if DateTimeConverter.DATETIME_COL in X.columns:
            X.drop(columns=DateTimeConverter.DATETIME_COL, inplace=True)

        return X, y

    def __log_debug_information(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | list | None = None,
        eval_set: list[tuple] | None = None,
        exclude_features_sources: list[str] | None = None,
        exclude_features: list[str] | None = None,
        calculate_metrics: bool | None = None,
        cv: Any | None = None,
        scoring: Any | None = None,
        estimator: Any | None = None,
        remove_outliers_calc_metrics: bool | None = None,
    ):
        try:
            resolved_api_key = self.api_key or os.environ.get(UPGINI_API_KEY)
            self.logger.info(
                f"Search keys: {self.search_keys}\n"
                f"Country code: {self.country_code}\n"
                f"Model task type: {self.model_task_type}\n"
                f"Api key presented?: {resolved_api_key is not None and resolved_api_key != ''}\n"
                f"Endpoint: {self.endpoint}\n"
                f"Runtime parameters: {self.runtime_parameters}\n"
                f"Date format: {self.date_format}\n"
                f"CV: {cv}\n"
                f"Shared datasets: {self.shared_datasets}\n"
                f"Random state: {self.random_state}\n"
                f"Generate features: {self.generate_features}\n"
                f"Round embeddings: {self.round_embeddings}\n"
                f"Detect missing search keys: {self.autodetect_search_keys}\n"
                f"Exclude columns: {self.exclude_columns}\n"
                f"Exclude features sources: {exclude_features_sources}\n"
                f"Exclude features: {exclude_features}\n"
                f"Calculate metrics: {calculate_metrics}\n"
                f"Scoring: {scoring}\n"
                f"Estimator: {estimator}\n"
                f"Remove target outliers: {remove_outliers_calc_metrics}\n"
                f"Exclude columns: {self.exclude_columns}\n"
                f"Passed search id: {self.search_id}\n"
                f"Search id from search task: {self._search_task.search_task_id if self._search_task else None}\n"
                f"Custom loss: {self.loss}\n"
                f"Logs enabled: {self.logs_enabled}\n"
                f"Raise validation error: {self.raise_validation_error}\n"
                f"Baseline score column: {self.baseline_score_column}\n"
                f"Client ip: {self.client_ip}\n"
                f"Client visitorId: {self.client_visitorid}\n"
                f"Add date if missing: {self.add_date_if_missing}\n"
                f"Disable force downsampling: {self.disable_force_downsampling}\n"
                f"Id columns: {self.id_columns}\n"
            )

            def sample(df):
                if isinstance(df, (pd.DataFrame, pd.Series)):
                    return df.head(10)
                else:
                    return df[:10]

            def print_datasets_sample():
                if X is not None:
                    self.logger.info(f"First 10 rows of the X with shape {X.shape}:\n{sample(X)}")
                if y is not None:
                    self.logger.info(f"First 10 rows of the y with shape {_num_samples(y)}:\n{sample(y)}")
                if eval_set is not None:
                    for idx, eval_pair in enumerate(eval_set):
                        eval_X: pd.DataFrame = eval_pair[0]
                        eval_y = eval_pair[1]
                        self.logger.info(
                            f"First 10 rows of the eval_X_{idx} with shape {eval_X.shape}:\n{sample(eval_X)}"
                        )
                        self.logger.info(
                            f"First 10 rows of the eval_y_{idx} with shape {_num_samples(eval_y)}:\n{sample(eval_y)}"
                        )

            do_without_pandas_limits(print_datasets_sample)

            maybe_date_col = SearchKey.find_key(self.search_keys, [SearchKey.DATE, SearchKey.DATETIME])
            if X is not None and maybe_date_col is not None and maybe_date_col in X.columns:
                # TODO cast date column to single dtype
                date_converter = DateTimeConverter(maybe_date_col, self.date_format, generate_cyclical_features=False)
                date_col_values = date_converter.to_date_ms(X)
                min_date = date_col_values.min()
                max_date = date_col_values.max()
                self.logger.info(f"Dates interval is ({min_date}, {max_date})")

        except Exception:
            self.logger.warning("Failed to log debug information", exc_info=True)

    def __handle_index_search_keys(self, df: pd.DataFrame, search_keys: dict[str, SearchKey]) -> pd.DataFrame:
        index_names = df.index.names if df.index.names != [None] else [DEFAULT_INDEX]
        index_search_keys = set(index_names).intersection(search_keys.keys())
        if len(index_search_keys) > 0:
            for index_name in index_search_keys:
                if index_name not in df.columns:
                    if df.index.names == [None]:
                        df[index_name] = df.index
                    else:
                        df[index_name] = df.index.get_level_values(index_name)
            df = df.reset_index(drop=True)
            if DEFAULT_INDEX in index_names:
                df = df.rename(columns={DEFAULT_INDEX: RENAMED_INDEX})
                search_keys[RENAMED_INDEX] = search_keys[DEFAULT_INDEX]
                del search_keys[DEFAULT_INDEX]

        return df

    def _add_current_date_as_key(
        self, df: pd.DataFrame, search_keys: dict[str, SearchKey], bundle: ResourceBundle, silent: bool = False
    ) -> pd.DataFrame:
        if (
            set(search_keys.values()) == {SearchKey.PHONE}
            or set(search_keys.values()) == {SearchKey.EMAIL}
            or set(search_keys.values()) == {SearchKey.HEM}
            or set(search_keys.values()) == {SearchKey.COUNTRY, SearchKey.POSTAL_CODE}
            or len(search_keys) == 0
            or set(search_keys.values()) == {SearchKey.CUSTOM_KEY}
        ):
            if not silent:
                self.__log_warning(bundle.get("current_date_added"))
            df[CURRENT_DATE_COL] = datetime.date.today()
            search_keys[CURRENT_DATE_COL] = SearchKey.DATE
            converter = DateTimeConverter(CURRENT_DATE_COL, generate_cyclical_features=False)
            df = converter.convert(df)
        return df

    @staticmethod
    def _get_group_columns(df: pd.DataFrame, search_keys: dict[str, SearchKey]) -> list[str]:
        search_key_priority = [SearchKey.PHONE, SearchKey.EMAIL, SearchKey.HEM, SearchKey.IP]
        for key_type in search_key_priority:
            if key_type in search_keys.values():
                return [col for col, t in search_keys.items() if t == key_type]

        return [
            col
            for col, t in search_keys.items()
            if t not in [SearchKey.DATE, SearchKey.DATETIME] and col in df.columns and df[col].dropna().nunique() > 1
        ]

    @staticmethod
    def _get_email_column(search_keys: dict[str, SearchKey]) -> str | None:
        cols = [col for col, t in search_keys.items() if t == SearchKey.EMAIL]
        if len(cols) > 1:
            raise Exception("More than one email column found after unnest")
        if len(cols) == 1:
            return cols[0]

    @staticmethod
    def _get_hem_column(search_keys: dict[str, SearchKey]) -> str | None:
        cols = [col for col, t in search_keys.items() if t == SearchKey.HEM]
        if len(cols) > 1:
            raise Exception("More than one hem column found after unnest")
        if len(cols) == 1:
            return cols[0]

    @staticmethod
    def _get_ip_column(search_keys: dict[str, SearchKey]) -> str | None:
        cols = [col for col, t in search_keys.items() if t == SearchKey.IP]
        if len(cols) > 1:
            raise Exception("More than one ip column found after unnest")
        if len(cols) == 1:
            return cols[0]

    @staticmethod
    def _get_phone_column(search_keys: dict[str, SearchKey]) -> str | None:
        for col, t in search_keys.items():
            if t == SearchKey.PHONE:
                return col

    @staticmethod
    def _get_country_column(search_keys: dict[str, SearchKey]) -> str | None:
        for col, t in search_keys.items():
            if t == SearchKey.COUNTRY:
                return col

    @staticmethod
    def _get_postal_column(search_keys: dict[str, SearchKey]) -> str | None:
        for col, t in search_keys.items():
            if t == SearchKey.POSTAL_CODE:
                return col

    @staticmethod
    def _get_date_column(search_keys: dict[str, SearchKey]) -> str | None:
        return SearchKey.find_key(search_keys, [SearchKey.DATE, SearchKey.DATETIME])

    def _explode_multiple_search_keys(
        self, df: pd.DataFrame, search_keys: dict[str, SearchKey], columns_renaming: dict[str, str]
    ) -> tuple[pd.DataFrame, dict[str, list[str]]]:
        # find groups of multiple search keys
        search_key_names_by_type: dict[SearchKey, list[str]] = {}
        for key_name, key_type in search_keys.items():
            search_key_names_by_type[key_type] = search_key_names_by_type.get(key_type, []) + [key_name]
        search_key_names_by_type = {
            key_type: key_names
            for key_type, key_names in search_key_names_by_type.items()
            if len(key_names) > 1 and key_type != SearchKey.CUSTOM_KEY
        }
        if len(search_key_names_by_type) == 0:
            return df, {}

        self.logger.info(f"Start exploding dataset by {search_key_names_by_type}. Size before: {len(df)}")
        multiple_keys_columns = [col for cols in search_key_names_by_type.values() for col in cols]
        other_columns = [col for col in df.columns if col not in multiple_keys_columns]
        exploded_dfs = []
        unnest_search_keys = {}

        for key_type, key_names in search_key_names_by_type.items():
            new_search_key = f"upgini_{key_type.name.lower()}_unnest"
            exploded_df = pd.melt(
                df, id_vars=other_columns, value_vars=key_names, var_name=SEARCH_KEY_UNNEST, value_name=new_search_key
            )
            exploded_dfs.append(exploded_df)
            for old_key in key_names:
                del search_keys[old_key]
            search_keys[new_search_key] = key_type
            unnest_search_keys[new_search_key] = key_names
            columns_renaming[new_search_key] = new_search_key

        df = pd.concat(exploded_dfs, ignore_index=True)
        self.logger.info(f"Finished explosion. Size after: {len(df)}")
        return df, unnest_search_keys

    @staticmethod
    def _add_fit_system_record_id(
        df: pd.DataFrame,
        search_keys: dict[str, SearchKey],
        id_name: str,
        target_name: str,
        columns_renaming: dict[str, str],
        id_columns: list[str] | None,
        cv: CVType | None,
        model_task_type: ModelTaskType,
        logger: logging.Logger | None = None,
        bundle: ResourceBundle = bundle,
    ) -> pd.DataFrame:
        original_index_name = df.index.name
        index_name = df.index.name or DEFAULT_INDEX
        original_order_name = "original_order"
        # Save original index
        df = df.reset_index().rename(columns={index_name: ORIGINAL_INDEX})
        # Save original order
        df = df.reset_index().rename(columns={DEFAULT_INDEX: original_order_name})

        # order by date and idempotent order by other keys and features

        sort_exclude_columns = [
            original_order_name,
            ORIGINAL_INDEX,
            EVAL_SET_INDEX,
            TARGET,
            "__target",
            ENTITY_SYSTEM_RECORD_ID,
        ]
        if DateTimeConverter.DATETIME_COL in df.columns:
            date_column = DateTimeConverter.DATETIME_COL
            sort_exclude_columns.append(FeaturesEnricher._get_date_column(search_keys))
        else:
            date_column = FeaturesEnricher._get_date_column(search_keys)
        sort_exclude_columns.append(date_column)
        columns_to_sort = [date_column] if date_column is not None else []

        do_sorting = True
        if id_columns and cv is not None and cv.is_time_series():
            # Check duplicates by date and id_columns
            reversed_columns_renaming = {v: k for k, v in columns_renaming.items()}
            renamed_id_columns = [reversed_columns_renaming.get(c, c) for c in id_columns]
            duplicate_check_columns = [c for c in renamed_id_columns if c in df.columns]
            if date_column is not None:
                duplicate_check_columns.append(date_column)

            duplicates = df.duplicated(subset=duplicate_check_columns, keep=False)
            if duplicates.any():
                raise ValueError(bundle.get("date_and_id_columns_duplicates").format(duplicates.sum()))
            else:
                columns_to_hash = list(set(list(search_keys.keys()) + renamed_id_columns + [target_name]))
                columns_to_hash = sort_columns(
                    df[columns_to_hash],
                    target_name,
                    search_keys,
                    model_task_type,
                    sort_exclude_columns,
                    logger=logger,
                )
        else:
            columns_to_hash = sort_columns(
                df, target_name, search_keys, model_task_type, sort_exclude_columns, logger=logger
            )

        def sort_df(df: pd.DataFrame) -> pd.DataFrame:
            search_keys_hash = "search_keys_hash"
            if len(columns_to_hash) > 0:
                factorized_df = df.copy()
                for col in columns_to_hash:
                    if col not in search_keys and not is_numeric_dtype(factorized_df[col]):
                        factorized_df[col] = factorized_df[col].factorize(sort=True)[0]
                df[search_keys_hash] = pd.util.hash_pandas_object(factorized_df[columns_to_hash], index=False)
                columns_to_sort.append(search_keys_hash)

            df = df.sort_values(by=columns_to_sort)

            if search_keys_hash in df.columns:
                df.drop(columns=search_keys_hash, inplace=True)
            return df

        if do_sorting:
            sorted_dfs = []
            if EVAL_SET_INDEX in df.columns:
                # Sort train and eval sets separately
                train = df[df[EVAL_SET_INDEX] == 0].copy()
                sorted_dfs.append(sort_df(train))

                for eval_set_index in df[EVAL_SET_INDEX].unique():
                    if eval_set_index == 0:
                        continue
                    eval_set_df = df[df[EVAL_SET_INDEX] == eval_set_index].copy()
                    sorted_dfs.append(sort_df(eval_set_df))

                df = pd.concat(sorted_dfs)
            else:
                df = sort_df(df)

        df = df.reset_index(drop=True).reset_index()
        # system_record_id saves correct order for fit
        df = df.rename(columns={DEFAULT_INDEX: id_name})

        # return original order
        df = df.set_index(ORIGINAL_INDEX)
        df.index.name = original_index_name
        df = df.sort_values(by=original_order_name).drop(columns=original_order_name)

        return df

    def __correct_target(self, df: pd.DataFrame) -> pd.DataFrame:
        target = df[self.TARGET_NAME]
        if is_string_dtype(target) or is_object_dtype(target):
            maybe_numeric_target = pd.to_numeric(target, errors="coerce")
            # If less than 5% is non numeric then leave this rows with NaN target and later it will be dropped
            if maybe_numeric_target.isna().sum() <= _num_samples(df) * 0.05:
                self.logger.info("Target column has less than 5% non numeric values. Change non numeric values to NaN")
                df[self.TARGET_NAME] = maybe_numeric_target
            else:
                # Suppose that target is multiclass and mark rows with unique target with NaN for later dropping
                self.logger.info("Target has more than 5% non numeric values. Change unique values to NaN")
                vc = target.value_counts()
                uniq_values = vc[vc == 1].index.to_list()
                for uniq_val in uniq_values:
                    df[self.TARGET_NAME] = np.where(df[self.TARGET_NAME] == uniq_val, np.nan, df[self.TARGET_NAME])

        return df

    def __add_country_code(self, df: pd.DataFrame, search_keys: dict[str, SearchKey]) -> pd.DataFrame:
        self.country_added = False

        if self.country_code is not None and SearchKey.COUNTRY not in search_keys.values():
            self.logger.info(f"Add COUNTRY column with {self.country_code} value")
            df[COUNTRY] = self.country_code
            search_keys[COUNTRY] = SearchKey.COUNTRY
            self.country_added = True

        if SearchKey.COUNTRY in search_keys.values():
            country_column = list(search_keys.keys())[list(search_keys.values()).index(SearchKey.COUNTRY)]
            df = CountrySearchKeyDetector.convert_country_to_iso_code(df, country_column)

        return df

    def __enrich(
        self,
        input_df: pd.DataFrame,
        result_features: pd.DataFrame | None,
        how: str = "inner",
        drop_system_record_id=True,
    ) -> pd.DataFrame:
        if result_features is None:
            self.logger.error(f"result features not found by search_task_id: {self.get_search_id()}")
            raise RuntimeError(self.bundle.get("features_wasnt_returned"))

        result_features = result_features.copy()
        if EVAL_SET_INDEX in result_features.columns:
            result_features = result_features.drop(columns=EVAL_SET_INDEX)

        comparing_columns = input_df.columns
        dup_features = [
            c
            for c in comparing_columns
            if c in result_features.columns and c not in [SYSTEM_RECORD_ID, ENTITY_SYSTEM_RECORD_ID]
        ]
        if len(dup_features) > 0:
            self.logger.warning(f"X contain columns with same name as returned from backend: {dup_features}")
            raise ValidationError(self.bundle.get("returned_features_same_as_passed").format(dup_features))

        # Handle index and column renaming
        original_index_name = input_df.index.name
        renamed_column = None

        # Handle column rename if it conflicts with index name
        if original_index_name in input_df.columns:
            renamed_column = f"{original_index_name}_renamed"
            input_df = input_df.rename(columns={original_index_name: renamed_column})

        # Reset index for the merge operation
        input_df = input_df.reset_index()

        # TODO drop system_record_id before merge
        # Merge with result features
        # Align dtypes for join key to avoid int/float merge warnings
        if ENTITY_SYSTEM_RECORD_ID in input_df.columns and ENTITY_SYSTEM_RECORD_ID in result_features.columns:
            input_is_float = pd.api.types.is_float_dtype(input_df[ENTITY_SYSTEM_RECORD_ID])
            result_is_float = pd.api.types.is_float_dtype(result_features[ENTITY_SYSTEM_RECORD_ID])
            if input_is_float or result_is_float:
                input_df[ENTITY_SYSTEM_RECORD_ID] = pd.to_numeric(
                    input_df[ENTITY_SYSTEM_RECORD_ID], errors="coerce"
                ).astype("float64")
                result_features[ENTITY_SYSTEM_RECORD_ID] = pd.to_numeric(
                    result_features[ENTITY_SYSTEM_RECORD_ID], errors="coerce"
                ).astype("float64")
        result_features = pd.merge(
            input_df,
            result_features,
            on=ENTITY_SYSTEM_RECORD_ID,
            how=how,
        )

        # Restore the index
        result_features = result_features.set_index(original_index_name or DEFAULT_INDEX)
        result_features.index.name = original_index_name

        # Restore renamed column if needed
        if renamed_column is not None:
            result_features = result_features.rename(columns={renamed_column: original_index_name})

        if drop_system_record_id:
            result_features = result_features.drop(columns=[SYSTEM_RECORD_ID, ENTITY_SYSTEM_RECORD_ID], errors="ignore")

        return result_features

    def __get_categorical_features(self) -> list[str]:
        features_meta = self._search_task.get_all_features_metadata_v2()
        if features_meta is None:
            raise Exception(self.bundle.get("missing_features_meta"))

        return [f.name for f in features_meta if f.type == "categorical" and f.name not in (self.id_columns or [])]

    def __prepare_feature_importances(
        self,
        clients_features_df: pd.DataFrame,
        updated_shaps: dict[str, float] | None = None,
        update_selected_features: bool = True,
        silent=False,
    ):
        if self._search_task is None:
            raise NotFittedError(self.bundle.get("transform_unfitted_enricher"))
        selected_features = self._search_task.get_selected_features(self._get_trace_id())
        features_meta = self._search_task.get_all_features_metadata_v2()
        if features_meta is None:
            raise Exception(self.bundle.get("missing_features_meta"))
        features_meta = deepcopy(features_meta)

        file_metadata_columns = self._search_task.get_file_metadata(self._get_trace_id()).columns
        file_meta_by_orig_name = {c.originalName: c for c in file_metadata_columns}
        original_names_dict = {c.name: c.originalName for c in file_metadata_columns}
        features_df = self._search_task.get_all_initial_raw_features(self._get_trace_id(), metrics_calculation=True)

        # To be sure that names with hash suffixes
        clients_features_df = clients_features_df.rename(columns=original_names_dict)

        self.feature_names_ = []
        self.external_source_feature_names = []
        self.feature_importances_ = []
        features_info = []
        features_info_without_links = []
        internal_features_info = []

        original_shaps = {original_names_dict.get(fm.name, fm.name): fm.shap_value for fm in features_meta}
        generated_aliases = self._column_name_aliases(
            self.fit_generated_features or [], self.fit_columns_renaming or {}
        )

        selected_features_meta = []
        for feature_meta in features_meta:
            original_name = original_names_dict.get(feature_meta.name, feature_meta.name)
            feature_meta.name = original_name

            file_meta = file_meta_by_orig_name.get(original_name)
            is_generated_feature = (
                file_meta is not None and file_meta.meaningType == FileColumnMeaningType.GENERATED_FEATURE
            ) or original_name in generated_aliases
            is_client_feature = original_name in clients_features_df.columns and not is_generated_feature

            if (
                selected_features is not None
                and feature_meta.name not in selected_features
                and not (is_client_feature and not self.fit_select_features)
            ):
                continue

            selected_features_meta.append(feature_meta)

            if updated_shaps is not None:
                updating_shap = updated_shaps.get(feature_meta.name)
                if updating_shap is None:
                    if feature_meta.shap_value != 0.0:
                        self.logger.warning(
                            f"WARNING: Shap value for feature {feature_meta.name} not found and will be set to 0.0"
                        )
                    updating_shap = 0.0
                feature_meta.shap_value = updating_shap

        if not self.fit_select_features:
            existing_names = {feature_meta.name for feature_meta in selected_features_meta}
            for client_column in sorted(self._get_original_client_columns()):
                if client_column not in existing_names:
                    selected_features_meta.append(
                        FeaturesMetadataV2(
                            name=client_column,
                            type="",
                            source="etalon",
                            hit_rate=100.0,
                            shap_value=0.0,
                        )
                    )

        selected_features_meta.sort(key=lambda m: (-m.shap_value, m.name))
        psi_keepers = self._psi_stability_keepers() if self.psi_values is not None else set()
        single_ensemble = len(self._ensemble_generated_metadata()) == 1

        for feature_meta in selected_features_meta:
            original_name = original_names_dict.get(feature_meta.name, feature_meta.name)
            file_meta = file_meta_by_orig_name.get(original_name)
            is_generated_feature = (
                file_meta is not None and file_meta.meaningType == FileColumnMeaningType.GENERATED_FEATURE
            ) or original_name in generated_aliases
            is_client_feature = original_name in clients_features_df.columns and not is_generated_feature

            # Model-input ads/AutoFE rows are only for the HTML report; the selected output is the score.
            if single_ensemble and not is_client_feature and not self._is_ensemble_feature(feature_meta.name):
                continue

            if not is_client_feature and not is_generated_feature:
                self.external_source_feature_names.append(original_name)

            if self.psi_values is not None:
                if original_name in self.psi_values:
                    feature_meta.psi_value = self.psi_values[original_name]
                elif feature_meta.name in self.psi_values:
                    feature_meta.psi_value = self.psi_values[feature_meta.name]
                elif original_name not in psi_keepers and feature_meta.name not in psi_keepers:
                    continue

                if original_name in self.unstable_features or feature_meta.name in self.unstable_features:
                    continue

            if original_shaps.get(feature_meta.name, 0.0) == 0.0 and not self._should_show_client_feature_in_report(
                is_client_feature, feature_meta.name
            ):
                continue

            if feature_meta.name == COUNTRY:  # constant synthetic column
                continue

            # Temporary workaround for duplicate features metadata
            if feature_meta.name in self.feature_names_:
                self.logger.warning(f"WARNING: Duplicate feature metadata: {feature_meta}")
                continue

            self.feature_names_.append(feature_meta.name)
            self.feature_importances_.append(_round_shap_value(feature_meta.shap_value))
            df_for_sample = features_df if feature_meta.name in features_df.columns else clients_features_df
            feature_info = FeatureInfo.from_metadata(
                feature_meta, df_for_sample, is_client_feature, is_generated_feature
            )
            features_info.append(feature_info.to_row(self.bundle))
            features_info_without_links.append(feature_info.to_row_without_links(self.bundle))
            internal_features_info.append(feature_info.to_internal_row(self.bundle))

        # Do not fall back to baseline/search-key columns when nothing real was selected
        # (common for ensemble + baseline_score searches) — treat as zero important features.
        if self._has_no_important_features() and self.feature_names_:
            self.logger.info("No important enrichment features; treating as zero important features")
            self.feature_names_ = []
            self.feature_importances_ = []
            features_info = []
            features_info_without_links = []
            internal_features_info = []

        if update_selected_features:
            self._search_task.update_selected_features(self._get_trace_id(), self.feature_names_)

        if len(features_info) > 0:
            self.features_info = pd.DataFrame(features_info)
            # If all drift score values are 0 or null, drop drift column
            drift_col = self.bundle.get("features_info_adversarial_drift")
            if drift_col in self.features_info.columns and (
                self.features_info[drift_col].astype(np.float64).fillna(0.0).eq(0.0).all()
            ):
                self.features_info.drop(columns=[drift_col], inplace=True)
            self._features_info_without_links = pd.DataFrame(features_info_without_links)
            self._internal_features_info = pd.DataFrame(internal_features_info)
            if not silent:
                do_without_pandas_limits(lambda: self.logger.info(f"Features info:\n{self._internal_features_info}"))

            self.relevant_data_sources = self._group_relevant_data_sources(self.features_info, self.bundle)
            self._relevant_data_sources_wo_links = self._group_relevant_data_sources(
                self._features_info_without_links, self.bundle
            )
            if not silent:
                do_without_pandas_limits(
                    lambda: self.logger.info(f"Relevant data sources:\n{self._relevant_data_sources_wo_links}")
                )
        else:
            self.features_info = self.EMPTY_FEATURES_INFO
            self._features_info_without_links = self.EMPTY_FEATURES_INFO
            self._internal_features_info = self.EMPTY_INTERNAL_FEATURES_INFO
            self.relevant_data_sources = self.EMPTY_DATA_SOURCES
            self._relevant_data_sources_wo_links = self.EMPTY_DATA_SOURCES
            self.logger.warning("Empty features info")

    def get_autofe_features_description(self, features_meta: list[FeaturesMetadataV2] | None = None):
        try:
            autofe_meta = self._search_task.get_autofe_metadata()
            if autofe_meta is None:
                return None
            if features_meta is None and len(self._internal_features_info) != 0:

                def to_feature_meta(row):
                    fm = FeaturesMetadataV2(
                        name=row[bundle.get("features_info_name")],
                        type="",
                        source="",
                        hit_rate=row[bundle.get("features_info_hitrate")],
                        shap_value=row[bundle.get("features_info_shap")],
                        data_source=row[bundle.get("features_info_source")],
                    )
                    return fm

                features_meta = self._internal_features_info.apply(to_feature_meta, axis=1).to_list()
            elif features_meta is None:
                features_meta = self._search_task.get_all_features_metadata_v2()

            descriptions = []
            used_names: set[str] = set()
            for m in autofe_meta:
                try:
                    orig_to_hashed = {
                        base_column.original_name: base_column.hashed_name for base_column in m.base_columns
                    }
                    parsed = Feature.from_formula(m.formula)
                    if not isinstance(parsed, Feature):
                        continue
                    autofe_feature = (
                        parsed.set_display_index(m.display_index or None)
                        .set_alias(m.alias)
                        .set_op_params(m.operator_params or {})
                        .rename_columns(orig_to_hashed)
                    )
                except Exception:
                    self.logger.exception(f"Failed to parse AutoFE formula: {m.formula}")
                    continue

                is_ts = isinstance(autofe_feature.op, TimeSeriesBase)
                if autofe_feature.op.is_vector and not is_ts:
                    continue

                source_names = [
                    bc.hashed_name for bc in m.base_columns if not is_ts or bc.original_name not in self.fit_search_keys
                ]
                self._add_autofe_description(
                    descriptions,
                    used_names,
                    self._match_autofe_meta_by_names(_generated_feature_names(m), features_meta, used_names),
                    source_names,
                    autofe_feature.get_all_operand_names(),
                )

            if len(descriptions) == 0:
                return None

            descriptions_df = (
                pd.DataFrame(descriptions)
                .fillna("")
                .sort_values(by="shap", ascending=False)
                .drop(columns="shap")
                .reset_index(drop=True)
            )
            return descriptions_df

        except Exception:
            self.logger.exception("Failed to generate AutoFE features description")
            return None

    @staticmethod
    def _group_relevant_data_sources(df: pd.DataFrame, bundle: ResourceBundle) -> pd.DataFrame:
        return (
            df.query(f"{bundle.get('features_info_provider')} != ''")
            .groupby([bundle.get("features_info_provider"), bundle.get("features_info_source")])
            .agg(
                shap_sum=(bundle.get("features_info_shap"), "sum"),
                row_count=(bundle.get("features_info_shap"), "count"),
            )
            .sort_values(by="shap_sum", ascending=False)
            .reset_index()
            .rename(
                columns={
                    "shap_sum": bundle.get("relevant_data_sources_all_shap"),
                    "row_count": bundle.get("relevant_data_sources_number"),
                }
            )
        )

    def __prepare_search_keys(
        self,
        x: pd.DataFrame,
        search_keys: dict[str, SearchKey],
        is_demo_dataset: bool,
        is_transform=False,
        silent_mode=False,
    ):
        for _, key_type in search_keys.items():
            if not isinstance(key_type, SearchKey):
                raise ValidationError(self.bundle.get("unsupported_type_of_search_key").format(key_type))

        valid_search_keys = {}
        unsupported_search_keys = {
            SearchKey.IP_RANGE_FROM,
            SearchKey.IP_RANGE_TO,
            SearchKey.IPV6_RANGE_FROM,
            SearchKey.IPV6_RANGE_TO,
            SearchKey.MSISDN_RANGE_FROM,
            SearchKey.MSISDN_RANGE_TO,
            # SearchKey.EMAIL_ONE_DOMAIN,
        }
        passed_unsupported_search_keys = unsupported_search_keys.intersection(search_keys.values())
        if len(passed_unsupported_search_keys) > 0:
            raise ValidationError(self.bundle.get("unsupported_search_key").format(passed_unsupported_search_keys))

        x_columns = [
            c
            for c in x.columns
            if c not in [TARGET, EVAL_SET_INDEX, SYSTEM_RECORD_ID, ENTITY_SYSTEM_RECORD_ID, SEARCH_KEY_UNNEST]
        ]

        for column_id, meaning_type in search_keys.items():
            column_name = None
            if isinstance(column_id, str):
                if column_id not in x.columns:
                    raise ValidationError(self.bundle.get("search_key_not_found").format(column_id, x_columns))
                column_name = column_id
                valid_search_keys[column_name] = meaning_type
            elif isinstance(column_id, int):
                if column_id >= x.shape[1]:
                    raise ValidationError(self.bundle.get("numeric_search_key_not_found").format(column_id, x.shape[1]))
                column_name = x.columns[column_id]
                valid_search_keys[column_name] = meaning_type
            else:
                raise ValidationError(self.bundle.get("unsupported_search_key_type").format(type(column_id)))

            if meaning_type == SearchKey.COUNTRY and self.country_code is not None:
                msg = self.bundle.get("search_key_country_and_country_code")
                self.logger.warning(msg)
                if not silent_mode:
                    self.__log_warning(msg)
                self.country_code = None

            if not self.__is_registered and not is_demo_dataset and meaning_type in SearchKey.personal_keys():
                msg = self.bundle.get("unregistered_with_personal_keys").format(meaning_type)
                self.logger.warning(msg)
                if not silent_mode:
                    self.__log_warning(msg)

                valid_search_keys[column_name] = SearchKey.CUSTOM_KEY
            else:
                if x[column_name].isnull().all() or (
                    (is_string_dtype(x[column_name]) or is_object_dtype(x[column_name]))
                    and (x[column_name].astype("string").str.strip() == "").all()
                ):
                    raise ValidationError(self.bundle.get("empty_search_key").format(column_name))

        if is_transform:
            fit_autodetected_search_keys = self._get_autodetected_search_keys()
            if fit_autodetected_search_keys is not None:
                for key in fit_autodetected_search_keys.keys():
                    if key not in x.columns:
                        raise ValidationError(
                            self.bundle.get("autodetected_search_key_not_found").format(key, x.columns)
                        )
                valid_search_keys.update(fit_autodetected_search_keys)
        elif self.autodetect_search_keys:
            valid_search_keys = self.__detect_missing_search_keys(x, valid_search_keys, is_demo_dataset)

        if len(valid_search_keys) > 0 and all(k == SearchKey.CUSTOM_KEY for k in valid_search_keys.values()):
            if self.__is_registered:
                msg = self.bundle.get("only_custom_keys")
            else:
                msg = self.bundle.get("unregistered_only_personal_keys")
            self.logger.warning(msg + f" Provided search keys: {search_keys}")
            # Current date will be added later
            # raise ValidationError(msg)

        if (
            len(valid_search_keys.values()) == 1
            and self.country_code is None
            and next(iter(valid_search_keys.values())) == SearchKey.DATE
            and not silent_mode
        ):
            msg = self.bundle.get("date_only_search")
            self.__log_warning(msg)

        maybe_date = [k for k, v in valid_search_keys.items() if v in [SearchKey.DATE, SearchKey.DATETIME]]
        if (self.cv is None or self.cv == CVType.k_fold) and len(maybe_date) > 0 and not silent_mode:
            date_column = next(iter(maybe_date))
            if x[date_column].nunique() > 0.9 * _num_samples(x) and not is_transform:
                msg = self.bundle.get("date_search_without_time_series")
                self.__log_warning(msg)

        if len(valid_search_keys) == 1:
            key, value = list(valid_search_keys.items())[0]
            # Show warning for country only if country is the only key
            if x[key].nunique() == 1:
                msg = self.bundle.get("single_constant_search_key").format(value, x[key].values[0])
                if not silent_mode:
                    self.__log_warning(msg)
                # TODO maybe raise ValidationError

        self.logger.info(f"Prepared search keys: {valid_search_keys}")

        # x = self._validate_empty_search_keys(x, valid_search_keys, is_transform=is_transform)

        return valid_search_keys

    def __show_metrics(
        self,
        scoring: Callable | str | None,
        estimator: Any | None,
        remove_outliers_calc_metrics: bool | None,
        progress_bar: ProgressBar | None = None,
        progress_callback: Callable[[SearchProgress], Any] | None = None,
    ):
        self.metrics = self.calculate_metrics(
            scoring=scoring,
            estimator=estimator,
            remove_outliers_calc_metrics=remove_outliers_calc_metrics,
            internal_call=True,
            progress_bar=progress_bar,
            progress_callback=progress_callback,
        )
        if self.metrics is not None:
            msg = self.bundle.get("quality_metrics_header")
            display_html_dataframe(self.metrics, self.metrics, msg)

    def __show_selected_features(self):
        try:
            _ = get_ipython()  # type: ignore

            if self._has_no_important_features():
                msg = self.bundle.get("features_info_zero_important_features")
                self.__log_warning(msg, show_support_link=True)
                return
            if self._has_single_ensemble_score():
                return
            if len(self.feature_names_) > 0:
                self.features_info_display_handle = display_html_dataframe(
                    self.features_info,
                    self._features_info_without_links,
                    self.bundle.get("relevant_features_header").format(len(self.feature_names_)),
                    display_id=f"features_info_{uuid.uuid4()}",
                )

                if len(self.relevant_data_sources) > 0:
                    self.data_sources_display_handle = display_html_dataframe(
                        self.relevant_data_sources,
                        self._relevant_data_sources_wo_links,
                        self.bundle.get("relevant_data_sources_header"),
                        display_id=f"data_sources_{uuid.uuid4()}",
                    )

                autofe_description = self.get_autofe_features_description()
                if autofe_description is not None and len(autofe_description) > 0:
                    self.logger.info(f"AutoFE descriptions: {autofe_description}")
                    self.autofe_features_display_handle = display_html_dataframe(
                        df=autofe_description,
                        internal_df=autofe_description,
                        header=self.bundle.get("autofe_descriptions_header"),
                        display_id=f"autofe_descriptions_{uuid.uuid4()}",
                    )
        except (ImportError, NameError):
            print(self._internal_features_info)

    def __show_report_button(self, display_id: str | None = None, display_handle=None):
        if self._has_no_important_features():
            return
        if self._has_single_ensemble_score():
            try:
                report_html = self._score_report_html()
                if report_html:
                    if not ipython_available():
                        return
                    return show_button_open_report(
                        report_html,
                        download_name=f"upgini-report-{self._report_search_id()}.html",
                        display_id=display_id,
                        display_handle=display_handle,
                    )
            except Exception as e:
                # PDF fallback follows: tell the user only if it fails too
                self.__log_report_failure("HTML", e, show_to_user=False)
        try:
            eval_sets_drift_df = self._get_eval_sets_drift_summary()

            return prepare_and_show_report(
                relevant_features_df=self._features_info_without_links,
                relevant_datasources_df=self.relevant_data_sources,
                metrics_df=self.metrics,
                autofe_descriptions_df=self.get_autofe_features_description(),
                search_id=self._report_search_id(),
                email=self.rest_client.get_current_email(),
                search_keys=self._search_key_names(),
                eval_sets_drift_df=eval_sets_drift_df,
                display_id=display_id,
                display_handle=display_handle,
            )
        except Exception as e:
            self.__log_report_failure("PDF", e)

    def _report_search_id(self) -> str:
        if self._search_task is not None:
            return self._search_task.search_task_id
        return self.search_id or ""

    def __log_report_failure(self, report_name: str, error: Exception, show_to_user: bool = True):
        """Log a failed report rendering with stack trace, root cause and search ids through the enricher
        logger (sent to Datadog) and, once per enricher, print a notice in the notebook.
        Never raises, so a broken report can't break fit/transform."""
        try:
            root = error
            for _ in range(10):  # bounded: exception chains can be cyclic
                cause = root.__cause__ or root.__context__
                if cause is None:
                    break
                root = cause
            root_cause = f"{type(root).__name__}: {root}"
            search_id = self._report_search_id()
            with MDC(
                correlation_id=self._get_trace_id(),
                search_id=search_id,
                search_task_id=search_id,
                report_type=report_name,
                error_type=type(error).__name__,
                root_cause=root_cause,
            ):
                self.logger.exception(self.bundle.get("REPORT_FAILED").format(report_name, search_id, root_cause))
            if show_to_user and report_name not in self._reported_report_failures:
                self._reported_report_failures.add(report_name)
                print(self.bundle.get("REPORT_FAILED_VISIBLE").format(report_name))
        except Exception:
            self.logger.exception("Failed to log report failure")

    def _get_eval_sets_drift_summary(self) -> Optional[pd.DataFrame]:
        """
        Build a summary table with drift AUC and top drifting features for each eval set.
        If there is only a single eval set or there is no drift information, None is returned.
        """
        if self._search_task is None or self._search_task.provider_metadata_v2 is None:
            return None

        rows: Dict[int, Dict[str, object]] = {}

        for provider_meta in self._search_task.provider_metadata_v2:
            if provider_meta.eval_set_metrics is None:
                continue

            for eval_metrics in provider_meta.eval_set_metrics:
                eval_idx = eval_metrics.eval_set_index

                if eval_idx not in rows:
                    rows[eval_idx] = {
                        "Eval set index": eval_idx,
                        "Drift AUC": None,
                        "Top drifting features": "",
                    }

                # Keep the maximum drift AUC across providers for the same eval set index
                auc = eval_metrics.drift_auc_score
                if auc is not None:
                    current_auc = rows[eval_idx]["Drift AUC"]
                    if current_auc is None or auc > current_auc:
                        rows[eval_idx]["Drift AUC"] = auc

                # Collect top drifting features using drift_scores ordering (descending by score)
                top_features: list[str] = []
                drift_scores = eval_metrics.drift_scores
                drift_removed_features = eval_metrics.drift_removed_features

                if drift_scores and drift_removed_features:
                    sorted_features = sorted(drift_removed_features, key=drift_scores.get, reverse=True)
                    top_features = sorted_features[:5]

                if top_features:
                    existing = rows[eval_idx]["Top drifting features"]
                    if existing:
                        merged = list(dict.fromkeys(str(existing).split(", ") + top_features))
                        rows[eval_idx]["Top drifting features"] = ", ".join(merged[:5])
                    else:
                        rows[eval_idx]["Top drifting features"] = ", ".join(top_features)

        if len(rows) <= 1:
            # We only show a separate table if we really have multiple eval sets
            return None

        data = sorted(rows.values(), key=lambda r: r["Eval set index"])
        return pd.DataFrame(data)

    def __detect_missing_search_keys(
        self,
        df: pd.DataFrame,
        search_keys: dict[str, SearchKey],
        is_demo_dataset: bool,
    ) -> dict[str, SearchKey]:
        sample = df.head(100)

        if SearchKey.DATE not in search_keys.values() and SearchKey.DATETIME not in search_keys.values():
            maybe_keys = DateSearchKeyDetector().get_search_key_columns(sample, search_keys)
            if len(maybe_keys) > 0:
                datetime_key = maybe_keys[0]
                new_keys = {datetime_key: SearchKey.DATETIME}
                search_keys.update(new_keys)
                self._add_autodetected_search_keys(new_keys)
                self.logger.info(f"Autodetected search key DATETIME in column {datetime_key}")
                print(self.bundle.get("datetime_detected").format(datetime_key))

        # if SearchKey.POSTAL_CODE not in search_keys.values() and check_need_detect(SearchKey.POSTAL_CODE):
        maybe_keys = PostalCodeSearchKeyDetector().get_search_key_columns(sample, search_keys)
        if maybe_keys:
            new_keys = {key: SearchKey.POSTAL_CODE for key in maybe_keys}
            search_keys.update(new_keys)
            self._add_autodetected_search_keys(new_keys)
            self.logger.info(f"Autodetected search key POSTAL_CODE in column {maybe_keys}")
            print(self.bundle.get("postal_code_detected").format(maybe_keys))

        if SearchKey.COUNTRY not in search_keys.values() and self.country_code is None:
            maybe_key = CountrySearchKeyDetector().get_search_key_columns(sample, search_keys)
            if maybe_key:
                new_keys = {maybe_key[0]: SearchKey.COUNTRY}
                search_keys.update(new_keys)
                self._add_autodetected_search_keys(new_keys)
                self.logger.info(f"Autodetected search key COUNTRY in column {maybe_key}")
                print(self.bundle.get("country_detected").format(maybe_key))

        if SearchKey.EMAIL not in search_keys.values() and SearchKey.HEM not in search_keys.values():
            maybe_keys = EmailSearchKeyDetector().get_search_key_columns(sample, search_keys)
            if maybe_keys:
                if self.__is_registered or is_demo_dataset:
                    new_keys = {key: SearchKey.EMAIL for key in maybe_keys}
                    search_keys.update(new_keys)
                    self._add_autodetected_search_keys(new_keys)
                    self.logger.info(f"Autodetected search key EMAIL in column {maybe_keys}")
                    print(self.bundle.get("email_detected").format(maybe_keys))
                else:
                    self.logger.warning(
                        f"Autodetected search key EMAIL in column {maybe_keys}."
                        " But not used because not registered user"
                    )
                    self.__log_warning(self.bundle.get("email_detected_not_registered").format(maybe_keys))

        # if SearchKey.PHONE not in search_keys.values() and check_need_detect(SearchKey.PHONE):
        maybe_keys = PhoneSearchKeyDetector().get_search_key_columns(sample, search_keys)
        if maybe_keys:
            if self.__is_registered or is_demo_dataset:
                new_keys = {key: SearchKey.PHONE for key in maybe_keys}
                search_keys.update(new_keys)
                self._add_autodetected_search_keys(new_keys)
                self.logger.info(f"Autodetected search key PHONE in column {maybe_keys}")
                print(self.bundle.get("phone_detected").format(maybe_keys))
            else:
                self.logger.warning(
                    f"Autodetected search key PHONE in column {maybe_keys}. " "But not used because not registered user"
                )
                self.__log_warning(self.bundle.get("phone_detected_not_registered"))

        return search_keys

    def _validate_binary_observations(self, y, task_type: ModelTaskType):
        if task_type == ModelTaskType.BINARY and (y.value_counts() < 1000).any():
            msg = self.bundle.get("binary_small_dataset")
            self.logger.warning(msg)
            print(msg)

    def _validate_PSI(self, df: pd.DataFrame):
        if EVAL_SET_INDEX in df.columns:
            train = df.query(f"{EVAL_SET_INDEX} == 0")
            eval1 = df.query(f"{EVAL_SET_INDEX} == 1")
        else:
            train = df
            eval1 = None

        # 1. Check train PSI
        half_train = round(len(train) / 2)
        part1 = train[:half_train]
        part2 = train[half_train:]
        train_psi_result = calculate_psi(part1[self.TARGET_NAME], part2[self.TARGET_NAME])
        if isinstance(train_psi_result, Exception):
            self.logger.exception("Failed to calculate train PSI", train_psi_result)
        elif train_psi_result > 0.2:
            self.__log_warning(self.bundle.get("train_unstable_target").format(train_psi_result))

        # 2. Check train-test PSI
        if eval1 is not None:
            train_test_psi_result = calculate_psi(train[self.TARGET_NAME], eval1[self.TARGET_NAME])
            if isinstance(train_test_psi_result, Exception):
                self.logger.exception("Failed to calculate test PSI", train_test_psi_result)
            elif train_test_psi_result > 0.2:
                self.__log_warning(self.bundle.get("eval_unstable_target").format(train_test_psi_result))

    def _dump_python_libs(self):
        try:
            from pip._internal.operations.freeze import freeze

            python_version = sys.version
            libs = list(freeze(local_only=True))
            self.logger.warning(f"User python {python_version} libs versions:\n{libs}")
        except Exception:
            self.logger.exception("Failed to dump python libs")

    def __display_support_link(self, link_text: str | None = None):
        support_link = self.bundle.get("support_link")
        link_text = link_text or self.bundle.get("support_text")
        try:
            from IPython.display import HTML, display

            _ = get_ipython()  # type: ignore
            self.logger.warning(f"Showing support link: {link_text}")
            display(HTML(f"""{link_text} <a href='{support_link}' target='_blank' rel='noopener noreferrer'>
                    here</a><br/>"""))
        except (ImportError, NameError):
            print(f"{link_text} at {support_link}")

    def _show_error(self, msg):
        try:
            _ = get_ipython()  # type: ignore
            print(Format.RED + Format.BOLD + msg + Format.END)
        except (ImportError, NameError):
            print(msg)

    def dump_input(
        self,
        X: pd.DataFrame | pd.Series,
        y: pd.DataFrame | pd.Series | None = None,
        eval_set: tuple | None = None,
    ):
        def dump_task(X_, y_, eval_set_, trace_id_):
            with MDC(correlation_id=trace_id_):
                try:
                    if isinstance(X_, pd.Series):
                        X_ = X_.to_frame()

                    with tempfile.TemporaryDirectory() as tmp_dir:
                        x_file_name = f"{tmp_dir}/x.parquet"
                        X_.to_parquet(x_file_name, compression="zstd")
                        uploading_file_size = Path(x_file_name).stat().st_size
                        if uploading_file_size > Dataset.MAX_UPLOADING_FILE_SIZE:
                            self.logger.warning(
                                f"Uploading file x.parquet is too large: {uploading_file_size} bytes. Skip it"
                            )
                            return
                        x_digest_sha256 = file_hash(x_file_name)
                        if self.rest_client.is_file_uploaded(trace_id_, x_digest_sha256):
                            self.logger.info(
                                f"File x.parquet was already uploaded with digest {x_digest_sha256}, skipping"
                            )
                        else:
                            self.rest_client.dump_input_file(trace_id_, x_file_name, "x.parquet", x_digest_sha256)

                        if y_ is not None:
                            if isinstance(y_, pd.Series):
                                y_ = y_.to_frame()
                            y_file_name = f"{tmp_dir}/y.parquet"
                            y_.to_parquet(y_file_name, compression="zstd")
                            uploading_file_size = Path(y_file_name).stat().st_size
                            if uploading_file_size > Dataset.MAX_UPLOADING_FILE_SIZE:
                                self.logger.warning(
                                    f"Uploading file y.parquet is too large: {uploading_file_size} bytes. Skip it"
                                )
                                return
                            y_digest_sha256 = file_hash(y_file_name)
                            if self.rest_client.is_file_uploaded(trace_id_, y_digest_sha256):
                                self.logger.info(
                                    f"File y.parquet was already uploaded with digest {y_digest_sha256}, skipping"
                                )
                            else:
                                self.rest_client.dump_input_file(trace_id_, y_file_name, "y.parquet", y_digest_sha256)

                            if eval_set_ is not None and len(eval_set_) > 0:
                                for idx, (eval_x_, eval_y_) in enumerate(eval_set_):
                                    if isinstance(eval_x_, pd.Series):
                                        eval_x_ = eval_x_.to_frame()
                                    eval_x_file_name = f"{tmp_dir}/eval_x_{idx}.parquet"
                                    eval_x_.to_parquet(eval_x_file_name, compression="zstd")
                                    uploading_file_size = Path(eval_x_file_name).stat().st_size
                                    if uploading_file_size > Dataset.MAX_UPLOADING_FILE_SIZE:
                                        self.logger.warning(
                                            f"Uploading file eval_x_{idx}.parquet is too large: "
                                            f"{uploading_file_size} bytes. Skip it"
                                        )
                                        return
                                    eval_x_digest_sha256 = file_hash(eval_x_file_name)
                                    if self.rest_client.is_file_uploaded(trace_id_, eval_x_digest_sha256):
                                        self.logger.info(
                                            f"File eval_x_{idx}.parquet was already uploaded with"
                                            f" digest {eval_x_digest_sha256}, skipping"
                                        )
                                    else:
                                        self.rest_client.dump_input_file(
                                            trace_id_,
                                            eval_x_file_name,
                                            f"eval_x_{idx}.parquet",
                                            eval_x_digest_sha256,
                                        )

                                    if isinstance(eval_y_, pd.Series):
                                        eval_y_ = eval_y_.to_frame()
                                    eval_y_file_name = f"{tmp_dir}/eval_y_{idx}.parquet"
                                    eval_y_.to_parquet(eval_y_file_name, compression="zstd")
                                    uploading_file_size = Path(eval_y_file_name).stat().st_size
                                    if uploading_file_size > Dataset.MAX_UPLOADING_FILE_SIZE:
                                        self.logger.warning(
                                            f"Uploading file eval_y_{idx}.parquet is too large: "
                                            f"{uploading_file_size} bytes. Skip it"
                                        )
                                        return
                                    eval_y_digest_sha256 = file_hash(eval_y_file_name)
                                    if self.rest_client.is_file_uploaded(trace_id_, eval_y_digest_sha256):
                                        self.logger.info(
                                            f"File eval_y_{idx}.parquet was already uploaded"
                                            f" with digest {eval_y_digest_sha256}, skipping"
                                        )
                                    else:
                                        self.rest_client.dump_input_file(
                                            trace_id_,
                                            eval_y_file_name,
                                            f"eval_y_{idx}.parquet",
                                            eval_y_digest_sha256,
                                        )
                except Exception:
                    self.logger.warning("Failed to dump input files", exc_info=True)

        try:
            trace_id = self._get_trace_id()
            Thread(target=dump_task, args=(X, y, eval_set, trace_id), daemon=True).start()
        except Exception:
            self.logger.warning("Failed to dump input files", exc_info=True)


def is_frames_equal(first, second, bundle: ResourceBundle) -> bool:
    if (isinstance(first, pd.DataFrame) and isinstance(second, pd.DataFrame)) or (
        isinstance(first, pd.Series) and isinstance(second, pd.Series)
    ):
        return first.equals(second)
    elif isinstance(first, np.ndarray) and isinstance(second, np.ndarray):
        return np.array_equal(first, second)
    elif type(first) is type(second):
        return first == second
    else:
        raise ValidationError(bundle.get("x_and_eval_x_diff_types").format(type(first), type(second)))


def drop_duplicates(df: pd.DataFrame | np.ndarray | Any) -> pd.DataFrame:
    if isinstance(df, pd.DataFrame):
        return df.drop_duplicates()
    elif isinstance(df, np.ndarray):
        return pd.DataFrame(df).drop_duplicates()
    else:
        return df
