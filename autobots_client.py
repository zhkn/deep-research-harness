"""
AutoBots Workflow HTTP Client

Async HTTP client for AutoBots workflow API with runWorkflow, getWorkflowResult,
and optional webhook callback support.

Reference: workflow_interface.txt
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional

import aiohttp
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)


class AutoBotsWfRequest(BaseModel):
    trace_id: str = Field(
        ..., alias="traceId", description="会话ID，每次工作流调用唯一标志，建议用UUID"
    )
    erp: str = Field(..., alias="erp", description="用户erp，必填")
    workflow_id: str = Field(..., alias="workflowId", description="工作流ID")
    ext_params: Dict[str, Any] = Field(
        default_factory=dict,
        alias="extParams",
        description="扩展参数，工作流入参放入此map中",
    )
    callback_url: Optional[str] = Field(
        None,
        alias="callbackUrl",
        description="回调url，POST请求。url不为空时，工作流运行结束会调用此url回传工作流运行结果",
    )

    model_config = ConfigDict(populate_by_name=True)


class AutoBotsResult(BaseModel):
    status: str = Field(..., description="执行状态：loading/running/finished/error")
    response: Optional[str] = Field(None, description="响应内容")
    response_all: Optional[str] = Field(
        None, alias="responseAll", description="完整响应"
    )
    finished: Optional[bool] = Field(None, description="是否结束")
    rel_doc: Optional[Any] = Field(None, alias="relDoc", description="相关文档")
    rel_app: Optional[Any] = Field(None, alias="relApp", description="相关应用")
    use_times: Optional[int] = Field(None, alias="useTimes", description="使用时长")
    use_tokens: Optional[int] = Field(
        None, alias="useTokens", description="使用 token 数"
    )
    result_map: Optional[Dict[str, Any]] = Field(
        None, alias="resultMap", description="工作流结果"
    )
    response_type: Optional[str] = Field(
        None, alias="responseType", description="响应类型"
    )
    voice_url: Optional[str] = Field(None, alias="voiceUrl", description="语音 URL")
    trace_id: Optional[str] = Field(None, alias="traceId", description="会话ID")
    req_id: Optional[str] = Field(None, alias="reqId", description="请求 ID")
    encrypted: Optional[bool] = Field(None, description="是否加密")
    think_content: Optional[str] = Field(
        None, alias="thinkContent", description="思考内容"
    )
    think_status: Optional[str] = Field(
        None, alias="thinkStatus", description="思考状态"
    )

    model_config = ConfigDict(populate_by_name=True)


class BotsResponse(BaseModel):
    code: int = Field(..., description="响应状态码，200表示成功")
    data: Optional[AutoBotsResult] = Field(None, description="响应数据")
    message: Optional[str] = Field(None, alias="msg", description="响应消息")

    model_config = ConfigDict(populate_by_name=True)


@dataclass
class AutoBotsClientConfig:
    base_url: str = "http://autobots-bk.jd.local/autobots/api/v1"
    agent_id: str = ""
    token: str = ""
    timeout: int = 300
    verify_ssl: bool = True
    poll_interval: float = 0.2


class AutoBotsClient:
    """
    Async HTTP client for AutoBots workflow API

    Usage:
        config = AutoBotsClientConfig(
            agent_id="your_agent_id",
            token="your_token"
        )
        client = AutoBotsClient(config)

        # Run workflow
        trace_id = await client.run_workflow(
            erp="user_erp",
            workflow_id="203",
            ext_params={"interview": "京东", "method": ""}
        )

        # Get result (polling)
        result = await client.wait_for_workflow_result(
            erp="user_erp",
            workflow_id="203",
            trace_id=trace_id
        )
    """

    def __init__(self, config: AutoBotsClientConfig):
        self.config = config
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        await self._get_session()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(ssl=self.config.verify_ssl)
            timeout = aiohttp.ClientTimeout(total=self.config.timeout)
            self._session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        return self._session

    def _get_headers(self) -> Dict[str, str]:
        return {
            "autobots-agent-id": self.config.agent_id,
            "autobots-token": self.config.token,
            "Content-Type": "application/json",
        }

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def run_workflow(
        self,
        erp: str,
        workflow_id: str,
        ext_params: Dict[str, Any],
        trace_id: Optional[str] = None,
        callback_url: Optional[str] = None,
    ) -> str:
        """
        Execute a workflow asynchronously

        Args:
            erp: User ERP
            workflow_id: Workflow ID to execute
            ext_params: Workflow parameters (key-value pairs)
            trace_id: Optional trace ID, auto-generated if not provided
            callback_url: Optional callback URL for result notification

        Returns:
            trace_id: The trace ID for this workflow execution

        Raises:
            Exception: If the API request fails
        """
        import uuid

        if trace_id is None:
            trace_id = str(uuid.uuid4())

        request = AutoBotsWfRequest(
            trace_id=trace_id,
            erp=erp,
            workflow_id=workflow_id,
            ext_params=ext_params,
            callback_url=callback_url,
        )

        url = f"{self.config.base_url}/runWorkflow"
        session = await self._get_session()

        try:
            logger.info(f"Running workflow {workflow_id} with trace_id: {trace_id}")
            async with session.post(
                url,
                headers=self._get_headers(),
                data=request.model_dump_json(by_alias=True),
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(
                        f"runWorkflow failed with status {response.status}: {error_text}"
                    )

                response_data = await response.json()
                bots_response = BotsResponse(**response_data)

                if bots_response.code != 200:
                    raise Exception(
                        f"runWorkflow API returned error code {bots_response.code}: "
                        f"{bots_response.message}"
                    )

                logger.info(
                    f"Workflow {workflow_id} started successfully. trace_id: {trace_id}"
                )
                return trace_id

        except Exception as e:
            logger.exception(f"runWorkflow failed: {e}")
            raise

    async def get_workflow_result(
        self, erp: str, workflow_id: str, trace_id: str
    ) -> AutoBotsResult:
        """
        Get workflow execution result (single query)

        Args:
            erp: User ERP
            workflow_id: Workflow ID
            trace_id: Trace ID from runWorkflow

        Returns:
            AutoBotsResult: Workflow execution result

        Raises:
            Exception: If the API request fails
        """
        request = AutoBotsWfRequest(
            trace_id=trace_id, erp=erp, workflow_id=workflow_id, ext_params={}
        )

        url = f"{self.config.base_url}/getWorkflowResult"
        session = await self._get_session()

        try:
            async with session.post(
                url,
                headers=self._get_headers(),
                data=request.model_dump_json(by_alias=True),
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(
                        f"getWorkflowResult failed with status {response.status}: {error_text}"
                    )

                response_data = await response.json()
                bots_response = BotsResponse(**response_data)

                if bots_response.code != 200:
                    raise Exception(
                        f"getWorkflowResult API returned error code {bots_response.code}: "
                        f"{bots_response.message}"
                    )

                if bots_response.data is None:
                    raise Exception("getWorkflowResult returned null data")

                return bots_response.data

        except Exception as e:
            logger.exception(f"getWorkflowResult failed: {e}")
            raise

    async def wait_for_workflow_result(
        self, erp: str, workflow_id: str, trace_id: str, timeout: Optional[int] = None
    ) -> AutoBotsResult:
        """
        Poll for workflow result until completion or timeout

        Args:
            erp: User ERP
            workflow_id: Workflow ID
            trace_id: Trace ID from runWorkflow
            timeout: Optional timeout in seconds (overrides config)

        Returns:
            AutoBotsResult: Workflow execution result with status=finished

        Raises:
            TimeoutError: If workflow doesn't complete within timeout
            Exception: If workflow fails or API error occurs
        """
        if timeout is None:
            timeout = self.config.timeout

        import time

        start_time = time.time()

        logger.info(
            f"Waiting for workflow {workflow_id} result. "
            f"trace_id: {trace_id}, timeout: {timeout}s"
        )

        while True:
            if time.time() - start_time > timeout:
                raise TimeoutError(
                    f"Workflow {workflow_id} did not complete within {timeout} seconds. "
                    f"trace_id: {trace_id}"
                )

            result = await self.get_workflow_result(erp, workflow_id, trace_id)

            if result.finished:
                if result.status == "error":
                    error_msg = (
                        f"Workflow {workflow_id} failed. "
                        f"trace_id: {trace_id}, "
                        f"result_map: {result.result_map}"
                    )
                    logger.error(error_msg)
                    raise Exception(error_msg)

                logger.info(
                    f"Workflow {workflow_id} completed successfully. "
                    f"trace_id: {trace_id}, "
                    # f"result: {result.result_map}"
                )
                return result

            logger.debug(
                f"Workflow {workflow_id} still running. "
                f"trace_id: {trace_id}, status: {result.status}"
            )

            await asyncio.sleep(self.config.poll_interval)


async def run_workflow_and_wait(
    erp: str,
    workflow_id: str,
    ext_params: Dict[str, Any],
    config: AutoBotsClientConfig,
    callback_url: Optional[str] = None,
    timeout: Optional[int] = None,
) -> AutoBotsResult:
    """
    Convenience function: Run workflow and wait for result

    Args:
        erp: User ERP
        workflow_id: Workflow ID
        ext_params: Workflow parameters
        config: AutoBotsClientConfig instance
        callback_url: Optional callback URL
        timeout: Optional timeout in seconds

    Returns:
        AutoBotsResult: Workflow execution result
    """
    async with AutoBotsClient(config) as client:
        trace_id = await client.run_workflow(
            erp=erp,
            workflow_id=workflow_id,
            ext_params=ext_params,
            callback_url=callback_url,
        )

        result = await client.wait_for_workflow_result(
            erp=erp, workflow_id=workflow_id, trace_id=trace_id, timeout=timeout
        )

        return result
