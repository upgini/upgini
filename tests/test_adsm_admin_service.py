import logging

import pytest
from requests_mock import Mocker

from upgini.ads_management.adsm_admin_service import AdsmAdminService
from upgini.data_source.data_source_publisher import DataSourcePublisher
from upgini.errors import HttpError, UnauthorizedError
from upgini.http import _RestClient


class _AdminClient:
    def __init__(self):
        self.request = None
        self.list_args = None
        self.upload_args = None
        self.create_response = {"package_id": "pkg-1"}
        self.list_response = {"packages": []}
        self.upload_response = "model-uploaded"
        self.update_response = {
            "email": "test.account@example.com",
            "available_only_from_russia": False,
            "mask_feature_values": True,
            "stub_inference": False,
            "internal": False,
            "demo_user": False,
        }
        self.update_error = None

    def union_search_tasks(self, request, trace_id):
        self.request = request
        return "merged-search-id"

    def create_api_request_package(self, request, trace_id):
        self.request = request
        return self.create_response

    def list_api_request_packages(self, target_user_email, trace_id, search_id=None):
        self.list_args = {
            "target_user_email": target_user_email,
            "trace_id": trace_id,
            "search_id": search_id,
        }
        return self.list_response

    def upload_autofe_model(self, file_path, metadata, trace_id):
        self.upload_args = {
            "file_path": file_path,
            "metadata": metadata,
            "trace_id": trace_id,
        }
        return self.upload_response

    def update_user_flags(self, request, trace_id):
        self.request = request
        if self.update_error is not None:
            raise self.update_error
        return self.update_response


def _admin_service() -> AdsmAdminService:
    service = AdsmAdminService.__new__(AdsmAdminService)
    service._rest_client = _AdminClient()
    service.logger = logging.getLogger("muted_logger")
    service.logger.setLevel("FATAL")
    return service


def test_union_search_tasks_sends_search_avg_date():
    service = _admin_service()

    search_id = service.union_search_tasks(
        ["search-a", "search-b"],
        "user@example.com",
        search_avg_date=" 2024-06-15 ",
    )

    assert search_id == "merged-search-id"
    assert service._rest_client.request == {
        "search_task_ids": ["search-a", "search-b"],
        "target_user_email": "user@example.com",
        "search_avg_date": "2024-06-15",
    }


def test_union_search_tasks_omits_blank_search_avg_date():
    service = _admin_service()

    service.union_search_tasks(["search-a"], "user@example.com", search_avg_date="  ")

    assert "search_avg_date" not in service._rest_client.request


def test_union_search_tasks_sends_available_only_from_russia():
    service = _admin_service()

    search_id = service.union_search_tasks(
        ["search-a", "search-b"],
        "user@example.com",
        available_only_from_russia=True,
    )

    assert search_id == "merged-search-id"
    assert service._rest_client.request == {
        "search_task_ids": ["search-a", "search-b"],
        "target_user_email": "user@example.com",
        "available_only_from_russia": True,
    }


def test_union_search_tasks_sends_available_only_from_russia_false():
    service = _admin_service()

    service.union_search_tasks(
        ["search-a"],
        "user@example.com",
        available_only_from_russia=False,
    )

    assert service._rest_client.request["available_only_from_russia"] is False


def test_union_search_tasks_omits_available_only_from_russia_when_unset():
    service = _admin_service()

    service.union_search_tasks(["search-a"], "user@example.com")

    assert "available_only_from_russia" not in service._rest_client.request


def test_union_search_tasks_requires_email():
    service = _admin_service()
    with pytest.raises(Exception, match="Empty target user email"):
        service.union_search_tasks(["search-a"], "")


def test_create_api_request_package_builds_request():
    service = _admin_service()

    response = service.create_api_request_package(
        target_user_email="crmcalls@example.com",
        total_requests=10000,
        valid_from="2026-01-01T00:00:00Z",
        valid_to="2026-12-31T23:59:59Z",
        package_type="Trial",
        search_id=" search-1 ",
    )

    assert response == {"package_id": "pkg-1"}
    assert service._rest_client.request == {
        "target_user_email": "crmcalls@example.com",
        "total_requests": 10000,
        "valid_from": "2026-01-01T00:00:00Z",
        "valid_to": "2026-12-31T23:59:59Z",
        "package_type": "Trial",
        "search_id": "search-1",
    }


def test_create_api_request_package_omits_blank_search_id():
    service = _admin_service()

    service.create_api_request_package(
        target_user_email="crmcalls@example.com",
        total_requests=1,
        valid_from="2026-01-01T00:00:00Z",
        valid_to="2026-12-31T23:59:59Z",
        search_id="  ",
    )

    assert "search_id" not in service._rest_client.request


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_user_email": "", "total_requests": 1, "valid_from": "a", "valid_to": "b"},
        {
            "target_user_email": "u@example.com",
            "total_requests": 0,
            "valid_from": "a",
            "valid_to": "b",
        },
        {
            "target_user_email": "u@example.com",
            "total_requests": 1,
            "valid_from": "",
            "valid_to": "b",
        },
    ],
)
def test_create_api_request_package_validates_input(kwargs):
    service = _admin_service()
    with pytest.raises(Exception):
        service.create_api_request_package(**kwargs)


def test_list_api_request_packages_forwards_args():
    service = _admin_service()

    response = service.list_api_request_packages(
        target_user_email="crmcalls@example.com",
        search_id="search-1",
    )

    assert response == {"packages": []}
    assert service._rest_client.list_args == {
        "target_user_email": "crmcalls@example.com",
        "trace_id": "trace_id",
        "search_id": "search-1",
    }


def test_list_api_request_packages_requires_email():
    service = _admin_service()
    with pytest.raises(Exception, match="Empty target user email"):
        service.list_api_request_packages(target_user_email="")


def test_upload_autofe_model_forwards_metadata(tmp_path):
    service = _admin_service()
    model_path = tmp_path / "model.cbm"
    model_path.write_bytes(b"model")

    service.upload_autofe_model(
        file_path=str(model_path),
        name="score-model",
        input_names=["f1", "f2"],
        search_id="search-1",
        date_column="event_date",
        score_name="score",
        model_type="CATBOOST",
        description="demo",
    )

    assert service._rest_client.upload_args["file_path"] == str(model_path)
    assert service._rest_client.upload_args["metadata"] == {
        "modelName": "score-model",
        "inputNames": ["f1", "f2"],
        "dateColumn": "event_date",
        "scoreName": "score",
        "searchTaskId": "search-1",
        "modelType": "CATBOOST",
        "description": "demo",
    }


def test_upload_autofe_model_rejects_invalid_type():
    service = _admin_service()
    with pytest.raises(ValueError, match="Invalid model type"):
        service.upload_autofe_model(
            file_path="model.cbm",
            name="score-model",
            input_names=["f1"],
            search_id="search-1",
            model_type="SKLEARN",
        )


def test_upload_autofe_model_surfaces_error_payload(tmp_path):
    service = _admin_service()
    service._rest_client.upload_response = "ERROR: upload failed"
    model_path = tmp_path / "model.cbm"
    model_path.write_bytes(b"model")

    with pytest.raises(Exception, match="ERROR: upload failed"):
        service.upload_autofe_model(
            file_path=str(model_path),
            name="score-model",
            input_names=["f1"],
            search_id="search-1",
        )


def test_admin_search_and_package_methods_live_on_adsm_admin_service():
    service = _admin_service()

    search_id = service.union_search_tasks(["search-a"], "user@example.com")
    package = service.create_api_request_package(
        target_user_email="crmcalls@example.com",
        total_requests=2,
        valid_from="2026-01-01T00:00:00Z",
        valid_to="2026-12-31T23:59:59Z",
    )
    listed = service.list_api_request_packages(target_user_email="crmcalls@example.com")

    assert search_id == "merged-search-id"
    assert package == {"package_id": "pkg-1"}
    assert listed == {"packages": []}
    assert not hasattr(DataSourcePublisher, "union_search_tasks")
    assert not hasattr(DataSourcePublisher, "create_api_request_package")
    assert not hasattr(DataSourcePublisher, "list_api_request_packages")


def test_publisher_upload_autofe_model_still_delegates(tmp_path):
    publisher = DataSourcePublisher.__new__(DataSourcePublisher)
    publisher._rest_client = _AdminClient()
    publisher.logger = logging.getLogger("muted_logger")
    publisher.logger.setLevel("FATAL")
    model_path = tmp_path / "model.cbm"
    model_path.write_bytes(b"model")

    publisher.upload_autofe_model(
        file_path=str(model_path),
        name="score-model",
        input_names=["f1"],
        search_id="search-1",
    )

    assert publisher._rest_client.upload_args["file_path"] == str(model_path)


def test_adsm_admin_service_init_matches_publisher(requests_mock: Mocker):
    backend = "https://search.example.test"
    api_key = "ops-api-key"
    requests_mock.post(
        backend + "/private/api/v2/security/refresh_access_token",
        json={"access_token": "adsm-access-token"},
    )

    service = AdsmAdminService(api_key=api_key, endpoint=backend, logs_enabled=False)
    publisher = DataSourcePublisher(api_key=api_key, endpoint=backend, logs_enabled=False)

    assert isinstance(service._rest_client, _RestClient)
    assert service._rest_client is publisher._rest_client
    assert service.logger.name == "muted_logger"


def test_update_user_requires_email():
    service = _admin_service()
    with pytest.raises(Exception, match="Empty target user email"):
        service.update_user("")
    with pytest.raises(Exception, match="Empty target user email"):
        service.update_user("   ")


def test_update_user_omits_unset_fields():
    service = _admin_service()

    response = service.update_user("test.account@example.com", mask_feature_values=True)

    assert response["mask_feature_values"] is True
    assert service._rest_client.request == {
        "email": "test.account@example.com",
        "mask_feature_values": True,
    }
    assert "available_only_from_russia" not in service._rest_client.request
    assert "stub_inference" not in service._rest_client.request
    assert "internal" not in service._rest_client.request
    assert "demo_user" not in service._rest_client.request
    assert "parent_user" not in service._rest_client.request


def test_update_user_sends_false_flags_when_passed():
    service = _admin_service()

    service.update_user(
        "test.account@example.com",
        available_only_from_russia=False,
        stub_inference=False,
        internal=False,
        demo_user=False,
    )

    assert service._rest_client.request == {
        "email": "test.account@example.com",
        "available_only_from_russia": False,
        "stub_inference": False,
        "internal": False,
        "demo_user": False,
    }


def test_update_user_passes_parent_email():
    service = _admin_service()
    service._rest_client.update_response["parent_user"] = "parent@example.com"

    response = service.update_user(
        "test.account@example.com",
        parent_user="parent@example.com",
    )

    assert response["parent_user"] == "parent@example.com"
    assert service._rest_client.request == {
        "email": "test.account@example.com",
        "parent_user": "parent@example.com",
    }


def test_update_user_surfaces_adsm_error():
    service = _admin_service()
    service._rest_client.update_error = HttpError('{"userMessage":"parent_user is invalid"}', 400)

    with pytest.raises(HttpError, match="parent_user is invalid") as exc:
        service.update_user("test.account@example.com", parent_user="missing@example.com")

    assert exc.value.status_code == 400


def _mock_refresh(requests_mock: Mocker, backend: str):
    requests_mock.post(
        backend + "/private/api/v2/security/refresh_access_token",
        json={"access_token": "adsm-access-token"},
    )


def test_rest_client_update_user_flags_patches_adsm(requests_mock: Mocker):
    backend = "https://search.example.flags"
    api_key = "ops-api-key"
    flags_url = backend + "/public/api/v1/user/flags"
    _mock_refresh(requests_mock, backend)
    requests_mock.patch(
        flags_url,
        json={
            "email": "test.account@example.com",
            "available_only_from_russia": False,
            "mask_feature_values": True,
            "stub_inference": False,
            "internal": False,
            "demo_user": False,
            "parent_user": "parent@example.com",
        },
    )
    client = _RestClient(backend, api_key)

    response = client.update_user_flags(
        {
            "email": "test.account@example.com",
            "mask_feature_values": True,
            "parent_user": "parent@example.com",
        },
        "trace-flags",
    )

    assert response["parent_user"] == "parent@example.com"
    patch_calls = [r for r in requests_mock.request_history if r.url == flags_url]
    assert len(patch_calls) == 1
    request = patch_calls[0]
    assert request.method == "PATCH"
    assert request.headers["Authorization"] == "Bearer adsm-access-token"
    assert request.headers["Authorization"] != "Bearer " + api_key
    assert request.headers["Accept"] == "application/json"
    assert request.headers["Trace-Id"] == "trace-flags"
    assert request.json() == {
        "email": "test.account@example.com",
        "mask_feature_values": True,
        "parent_user": "parent@example.com",
    }


def test_rest_client_update_user_flags_raises_http_error(requests_mock: Mocker):
    backend = "https://search.example.flags-error"
    flags_url = backend + "/public/api/v1/user/flags"
    _mock_refresh(requests_mock, backend)
    requests_mock.patch(
        flags_url,
        status_code=404,
        text='{"userMessage":"Oh! Server did something wrong, please try again later"}',
    )
    client = _RestClient(backend, "ops-api-key")

    with pytest.raises(HttpError) as exc:
        client.update_user_flags({"email": "missing@example.com"}, "trace-404")

    assert exc.value.status_code == 404
    assert "Oh! Server did something wrong" in str(exc.value)


def test_rest_client_update_user_flags_raises_unauthorized(requests_mock: Mocker):
    backend = "https://search.example.flags-401"
    flags_url = backend + "/public/api/v1/user/flags"
    _mock_refresh(requests_mock, backend)
    requests_mock.patch(
        flags_url,
        status_code=401,
        text='{"userMessage":"Invalid authorization. Check your API Key or re-authorize via email to get new API key"}',
    )
    client = _RestClient(backend, "ops-api-key")

    with pytest.raises(UnauthorizedError) as exc:
        client.update_user_flags({"email": "test.account@example.com"}, "trace-401")

    assert exc.value.status_code == 401


def test_package_imports_adsm_admin_service():
    import upgini
    from upgini.ads_management import AdsmAdminService as ImportedAdminService

    assert upgini is not None
    assert ImportedAdminService is AdsmAdminService
