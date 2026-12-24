import logging
import uuid
from typing import Dict, List, Literal, Optional, Union

from upgini.http import LoggerFactory, get_rest_client
from upgini.mdc import MDC


class AdsmAdminService:
    SEARCH_AVG_DATE_FIELD = "search_avg_date"
    AVAILABLE_ONLY_FROM_RUSSIA_FIELD = "available_only_from_russia"

    def __init__(self, api_key: Optional[str] = None, endpoint: Optional[str] = None, logs_enabled=True):
        self._rest_client = get_rest_client(endpoint, api_key)
        if logs_enabled:
            self.logger = LoggerFactory().get_logger(endpoint, api_key)
        else:
            self.logger = logging.getLogger("muted_logger")
            self.logger.setLevel("FATAL")

    def union_search_tasks(
        self,
        search_ids: List[str],
        target_user_email: str,
        selected_features: Optional[List[str]] = None,
        exclude_features: Optional[List[str]] = None,
        search_avg_date: Optional[str] = None,
        available_only_from_russia: Optional[bool] = None,
    ) -> str:
        if not search_ids:
            raise Exception("Empty search ids list")

        if not target_user_email:
            raise Exception("Empty target user email")

        request = {
            "search_task_ids": search_ids,
            "target_user_email": target_user_email,
        }
        if selected_features:
            request["selected_features"] = selected_features
        if exclude_features:
            request["exclude_features"] = exclude_features
        if isinstance(search_avg_date, str) and search_avg_date.strip():
            request[self.SEARCH_AVG_DATE_FIELD] = search_avg_date.strip()
        if isinstance(available_only_from_russia, bool):
            request[self.AVAILABLE_ONLY_FROM_RUSSIA_FIELD] = available_only_from_russia

        response = self._rest_client.union_search_tasks(request, "trace_id")
        print(response)
        return response

    def create_api_request_package(
        self,
        target_user_email: str,
        total_requests: int,
        valid_from: str,
        valid_to: str,
        package_type: str = "Paid",
        search_id: Optional[str] = None,
    ) -> dict:
        """Create an online API request package for a user (optional search_id scope).

        Calls prod OT manage API (``online/api/create_api_request_package`` → Scylla).
        Requires API_KEY with ads-manager-admin role.
        """
        if not target_user_email:
            raise Exception("Empty target user email")
        if total_requests is None or int(total_requests) <= 0:
            raise Exception("total_requests must be a positive integer")
        if not valid_from or not valid_to:
            raise Exception("valid_from and valid_to are required (ISO-8601)")

        request: Dict[str, Union[str, int]] = {
            "target_user_email": target_user_email,
            "total_requests": int(total_requests),
            "valid_from": valid_from,
            "valid_to": valid_to,
            "package_type": package_type,
        }
        if isinstance(search_id, str) and search_id.strip():
            request["search_id"] = search_id.strip()

        response = self._rest_client.create_api_request_package(request, "trace_id")
        print(response)
        return response

    def list_api_request_packages(
        self,
        target_user_email: str,
        search_id: Optional[str] = None,
    ) -> dict:
        """List API request packages and remaining quota via prod OT manage API."""
        if not target_user_email:
            raise Exception("Empty target user email")
        response = self._rest_client.list_api_request_packages(
            target_user_email, "trace_id", search_id=search_id
        )
        print(response)
        return response

    def upload_autofe_model(
        self,
        file_path: str,
        name: str,
        input_names: List[str],
        search_id: str,
        date_column: Optional[str] = None,
        score_name: Optional[str] = None,
        model_type: Optional[Literal["ONNX", "CATBOOST"]] = None,
        description: str = "",
    ):
        if model_type is not None and model_type not in ["ONNX", "CATBOOST"]:
            raise ValueError(f"Invalid model type: {model_type}. Available values: ONNX, CATBOOST")
        metadata = {
            "modelName": name,
            "inputNames": input_names,
            "dateColumn": date_column,
            "scoreName": score_name,
            "searchTaskId": search_id,
            "modelType": model_type or "CATBOOST",
            "description": description,
        }

        trace_id = str(uuid.uuid4())
        with MDC(trace_id=trace_id):
            try:
                result = self._rest_client.upload_autofe_model(file_path, metadata, trace_id)
                if "ERROR" in result:
                    raise Exception(result)
                print(result)
            except Exception:
                self.logger.exception("Failed to upload autofe model")
                raise

    def update_user(
        self,
        email: str,
        available_only_from_russia: Optional[bool] = None,
        mask_feature_values: Optional[bool] = None,
        stub_inference: Optional[bool] = None,
        internal: Optional[bool] = None,
        demo_user: Optional[bool] = None,
        parent_user: Optional[str] = None,
    ) -> dict:
        """Patch another user's flags through ADSM. Omitted fields stay unchanged.

        Requires an API_KEY whose access JWT includes the ads-manager-admin role.
        """
        if not email or not str(email).strip():
            raise Exception("Empty target user email")

        request: Dict[str, Union[str, bool]] = {"email": email}
        if isinstance(available_only_from_russia, bool):
            request["available_only_from_russia"] = available_only_from_russia
        if isinstance(mask_feature_values, bool):
            request["mask_feature_values"] = mask_feature_values
        if isinstance(stub_inference, bool):
            request["stub_inference"] = stub_inference
        if isinstance(internal, bool):
            request["internal"] = internal
        if isinstance(demo_user, bool):
            request["demo_user"] = demo_user
        if parent_user is not None:
            request["parent_user"] = parent_user

        trace_id = str(uuid.uuid4())
        with MDC(trace_id=trace_id):
            try:
                response = self._rest_client.update_user_flags(request, trace_id)
                print(response)
                return response
            except Exception:
                self.logger.exception("Failed to update user flags")
                raise
