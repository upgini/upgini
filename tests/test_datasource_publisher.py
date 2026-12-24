import json

import pytest
from requests_mock import Mocker

from upgini import SearchKey
from upgini.data_source.data_source_publisher import DataSourcePublisher
from upgini.errors import HttpError
from upgini.http import _RestClient
from upgini.metadata import AdsHint, AdsHintType


def test_build_place_request_with_ads_hints():
    ads_hints: list[AdsHint] = [
        AdsHint(
            adsHintType=AdsHintType.DATE_CLUSTER_KEY,
            hintColumnName="clustered_date",
            fullyQualifiedTableName="my-dataset.table_with_clustered_date",
        )
    ]
    print(f"1. Type of ads_hints: {type(ads_hints)}")
    print(f"2. Length of ads_hints: {len(ads_hints)}")

    for i, item in enumerate(ads_hints):
        print(f"3. Item {i} type: {type(item)}")
        print(f"4. Item {i}: {item}")
    ads_hints_as_dict = [hint.model_dump() for hint in ads_hints]  # Wrap in another list

    print(ads_hints_as_dict)
    req = DataSourcePublisher.build_place_request(
        data_table_uri="bq://my-project-dev.my-dataset.view_with_clustered_column",
        search_keys={"msisdn": SearchKey.PHONE, "clustered_date": SearchKey.DATE},
        date_format="%Y-%m-%d",
        update_frequency="Daily",
        snapshot_frequency_days=36000,
        generate_runtime_embeddings=[],
        exclude_raw=[],
        exclude_from_autofe_generation=[],
        sort_column="row_num",
        ads_hints=ads_hints,
    )
    req_as_json = json.dumps(req, indent=2)
    req_as_dict_from_json = json.loads(req_as_json)
    expected = {
        "adsHints": [
            {
                "adsHintType": "DATE_CLUSTER_KEY",
                "fullyQualifiedTableName": "my-dataset.table_with_clustered_date",
                "hintColumnName": "clustered_date",
            }
        ],
        "dataTableUri": "bq://my-project-dev.my-dataset.view_with_clustered_column",
        "dateFormat": "%Y-%m-%d",
        "excludeColumns": None,
        "excludeFromGeneration": [],
        "excludeRaw": [],
        "featuresForEmbeddings": {},
        "forceGeneration": "false",
        "generateRuntimeEmbeddingsFeatures": [],
        "hashFeatureNames": "false",
        "joinDateAbsLimitDays": None,
        "searchKeys": {"clustered_date": "DATE", "msisdn": "MSISDN"},
        "snapshotFrequencyDays": 36000,
        "sortColumn": "row_num",
        "updateFrequency": "Daily",
    }
    assert req_as_dict_from_json == expected


def _mock_refresh(requests_mock: Mocker, backend: str):
    requests_mock.post(
        backend + "/private/api/v2/security/refresh_access_token",
        json={"access_token": "adsm-access-token"},
    )


def test_rest_client_create_api_request_package_calls_ot(requests_mock: Mocker):
    backend = "https://search.upgini.com"
    api_key = "ops-api-key"
    create_url = backend + "/online/api/create_api_request_package"
    _mock_refresh(requests_mock, backend)
    requests_mock.post(
        create_url,
        json={
            "package_id": "pkg-1",
            "total_requests": 10,
            "remaining_requests": 10,
            "status": "Pending",
        },
    )
    client = _RestClient(backend, api_key)

    response = client.create_api_request_package(
        {
            "target_user_email": "crmcalls@example.com",
            "total_requests": 10,
            "valid_from": "2026-01-01T00:00:00Z",
            "valid_to": "2026-12-31T23:59:59Z",
            "package_type": "Trial",
        },
        "trace-1",
    )

    assert response["package_id"] == "pkg-1"
    create_calls = [r for r in requests_mock.request_history if r.url == create_url]
    assert len(create_calls) == 1
    request = create_calls[0]
    assert request.headers["Authorization"] == "Bearer ops-api-key"
    assert request.headers["Trace-Id"] == "trace-1"
    assert "public/api/v2/user/api-request-packages" not in request.url
    assert request.headers["Authorization"] != "Bearer adsm-access-token"


def test_rest_client_list_api_request_packages_calls_ot(requests_mock: Mocker):
    backend = "https://search.upgini.com"
    api_key = "ops-api-key"
    list_url = backend + "/online/api/list_api_request_packages"
    _mock_refresh(requests_mock, backend)
    requests_mock.get(
        list_url,
        json={"packages": [{"package_id": "pkg-1", "remaining_requests": 9}]},
    )
    client = _RestClient(backend, api_key)

    response = client.list_api_request_packages(
        "crmcalls@example.com", "trace-2", search_id="search-1"
    )

    assert response["packages"][0]["package_id"] == "pkg-1"
    list_calls = [
        r for r in requests_mock.request_history if r.path_url.startswith("/online/api/list_api_request_packages?")
    ]
    assert len(list_calls) == 1
    request = list_calls[0]
    assert "target_user_email=crmcalls%40example.com" in request.url
    assert "search_id=search-1" in request.url
    assert request.headers["Authorization"] == "Bearer ops-api-key"
    assert "public/api/v2/user/api-request-packages" not in request.url


def test_rest_client_create_api_request_package_raises_http_error(requests_mock: Mocker):
    backend = "https://search.upgini.com"
    create_url = backend + "/online/api/create_api_request_package"
    _mock_refresh(requests_mock, backend)
    requests_mock.post(create_url, status_code=403, text='{"errorMessage":"forbidden"}')
    client = _RestClient(backend, "ops-api-key")

    with pytest.raises(HttpError) as exc:
        client.create_api_request_package(
            {
                "target_user_email": "crmcalls@example.com",
                "total_requests": 1,
                "valid_from": "2026-01-01T00:00:00Z",
                "valid_to": "2026-12-31T23:59:59Z",
                "package_type": "Trial",
            },
            "trace-3",
        )

    assert exc.value.status_code == 403
