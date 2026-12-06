# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from tests.entrypoints.test_async_omni import get_async_omni_instance
from vllm_omni.diffusion.output_formatter import _build_multimodal_output, normalize_diffusion_postprocess_output
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.entrypoints.serve.policy_batch_api import _build_sampling_params, router
from vllm_omni.entrypoints.serve.weight_transfer_api import router as weight_router
from vllm_omni.lora.weight_transfer import MergedLoRAIPCWeightTransferEngine
from vllm_omni.worker.base import OmniGPUWorkerBase

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
@pytest.mark.parametrize("expected", ["7", None])
async def test_batch_step_checks_version_after_pause(expected):
    parked = asyncio.Event()
    versions = []

    async def submit(**kwargs):
        versions.append(engine.get_weight_version())
        replay = await client.post("/start_weight_update", json={"update_id": "committed"})
        assert replay.status_code == 200 and replay.json()["outcome"] == "COMMITTED"
        update = await client.post("/start_weight_update", json={"update_id": "next"})
        assert update.status_code == 409, update.text

    async def outputs(*args):
        payload = normalize_diffusion_postprocess_output({"actions": [[1]], "model_actions": [[2]]})
        yield SimpleNamespace(multimodal_output=_build_multimodal_output(payload, None))

    engine = get_async_omni_instance(fake_add_request=submit)
    engine._paused = True
    engine._committed_update_ids = {"committed": "7"}
    engine._weight_version = "7"
    engine._policy_readers = 0
    engine._policy_update_starting = False
    engine._check_frontend_admission = parked.set
    engine._process_orchestrator_results = outputs
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="Pi05Pipeline")
    app = FastAPI()
    app.include_router(router)
    app.include_router(weight_router)
    app.state.engine_client = engine
    body = {"items": [{"item_id": "left", "robot_obs": {}}], "batched_response": True}
    if expected is not None:
        body["expected_policy_version"] = expected
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.post("/v1/realtime/batch_step", json=body))
        await asyncio.wait_for(parked.wait(), 5)
        async with engine._pause_cond:
            engine._weight_version = "8"
            engine._paused = False
            engine._pause_cond.notify_all()
        response = await asyncio.wait_for(request, 5)
    assert response.json()["actual_policy_version"] == "8"
    assert engine._policy_readers == 0
    if expected is not None:
        assert response.status_code == 409
        assert versions == []
    else:
        assert response.status_code == 200
        assert response.json()["model_actions"] == [[2]]
        assert response.json()["actions"] == [[1]]
        assert versions == ["8"]


@pytest.mark.parametrize("with_batch", [True, False])
def test_raw_single_observation_preserves_pipeline_contract(with_batch):
    obs = {"prompt": "open"}
    params, ids = _build_sampling_params({"items": [{"item_id": "left", "robot_obs": obs}]}, raw_batch=with_batch)
    assert ids == ["left"]
    assert params.extra_args["robot_obs"] == ([obs] if with_batch else obs)


def test_preprocessed_row_ids_match_the_batch():
    body = {"preprocessed_inputs": {"lang_tokens": [[2, 4], [2, 9]]}, "item_ids": ["right", "left"]}
    _, ids = _build_sampling_params(body)
    assert ids == ["right", "left"]
    with pytest.raises(HTTPException, match="one ID per input row"):
        _build_sampling_params({**body, "item_ids": ["left"]})


@pytest.mark.parametrize("items", [[{}], [{"robot_obs": []}], [{"robot_obs": {}, "noise": [1]}, {"robot_obs": {}}]])
def test_invalid_raw_batch_is_a_client_error(items):
    with pytest.raises(HTTPException) as exc:
        _build_sampling_params({"items": items}, raw_batch=True)
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_rollout_waits_for_weight_commit():
    starting = asyncio.Event()
    parked = asyncio.Event()
    acknowledge_start = asyncio.Event()
    versions = []

    async def rpc(method, *args):
        if method == "start_weight_update_with_id":
            starting.set()
            await acknowledge_start.wait()

    async def submit(**kwargs):
        versions.append(engine.get_weight_version())

    async def outputs(*args):
        yield SimpleNamespace(multimodal_output={"actions": [[1]]})

    engine = get_async_omni_instance(fake_add_request=submit)
    engine._weight_version = "7"
    engine._policy_readers = 0
    engine._policy_update_starting = False
    engine._weight_transfer_rpc = rpc
    engine._check_frontend_admission = parked.set
    engine._process_orchestrator_results = outputs
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="Pi05Pipeline")
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = engine
    body = {"items": [{"item_id": "left", "robot_obs": {}}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        update = asyncio.create_task(engine.start_weight_update(update_id="update-8"))
        await asyncio.wait_for(starting.wait(), 5)
        request = asyncio.create_task(client.post("/v1/realtime/batch_step", json=body))
        await asyncio.wait_for(parked.wait(), 5)
        assert not request.done() and not versions
        acknowledge_start.set()
        await asyncio.wait_for(update, 5)
        assert not request.done() and not versions
        await engine.finish_weight_update(weight_version="8", update_id="update-8")
        result = await asyncio.wait_for(request, 5)
    assert result.status_code == 200 and result.json()["actual_policy_version"] == "8"
    assert versions == ["8"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "evaluate", "train", "reload"),
    [(None, False, False, False), ("Pi05Pipeline", True, True, True), ("Gr00tN1d7Pipeline", True, False, False)],
)
async def test_capabilities_only_advertise_model_implementations(model, evaluate, train, reload):
    app = FastAPI()
    app.include_router(router)
    config = SimpleNamespace(model_class_name=model) if model else None
    app.state.engine_client = SimpleNamespace(get_diffusion_od_config=lambda: config, weight_transfer_enabled=True)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        caps = (await client.get("/v1/rl/capabilities")).json()
        assert (caps["eval"], caps["train_trace"], caps["weight_reload"]) == (evaluate, train, reload)
        if not train:
            response = await client.post(
                "/v1/realtime/batch_step", json={"preprocessed_inputs": {"lang_tokens": [[2]]}}
            )
            assert response.status_code == 422


@pytest.mark.asyncio
async def test_foreign_update_cannot_end_active_session():
    engine = get_async_omni_instance()
    calls = []

    async def rpc(method, args=()):
        calls.append((method, args))
        return [True]

    engine._weight_transfer_rpc = rpc
    app = FastAPI()
    app.include_router(weight_router)
    app.state.engine_client = engine
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/start_weight_update", json={"update_id": "123"})).status_code == 200
        for route in ("abort_weight_update", "finish_weight_update"):
            assert (await client.post(f"/{route}", json={"update_id": 123})).status_code == 400
            for payload in ({"update_id": "B"}, {}):
                assert (await client.post(f"/{route}", json=payload)).status_code == 409
        assert calls == [("start_weight_update_with_id", ("123",))]
        assert engine.get_weight_version() == "0"
        result = await client.post("/finish_weight_update", json={"update_id": "123", "weight_version": "1"})
        assert result.status_code == 200 and result.json()["weight_version"] == "1"
        assert calls[-1] == ("finish_weight_update", ())


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_raises", [False, True], ids=["abort-returned-false", "cleanup-raised"])
@pytest.mark.parametrize("worker_cls", [DiffusionWorker, OmniGPUWorkerBase], ids=["diffusion", "ar"])
async def test_uncertain_rollback_blocks_old_policy(cleanup_raises, worker_cls):
    abort = Mock(return_value=False, side_effect=RuntimeError("cleanup failed") if cleanup_raises else None)
    worker = object.__new__(worker_cls)
    worker.weight_transfer_engine = Mock(spec=MergedLoRAIPCWeightTransferEngine)
    worker.weight_transfer_engine.abort_weight_update = abort
    worker.model_runner = SimpleNamespace(pipeline=object())  # No model-specific recovery hook.
    worker._weight_update_active = True
    worker._weight_update_id = "next"

    submit = AsyncMock()
    engine = get_async_omni_instance(fake_add_request=submit)
    engine._active_update_id = "next"
    engine._weight_version = "7"
    engine._policy_readers = 0
    engine._policy_update_starting = False
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="Gr00tN1d7Pipeline")

    async def rpc(method, args=()):
        assert method == "abort_weight_update" and args == ("next",)
        return [worker.abort_weight_update(*args)]

    engine._weight_transfer_rpc = rpc
    app = FastAPI()
    app.include_router(weight_router)
    app.include_router(router)
    app.state.engine_client = engine
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/abort_weight_update", json={"update_id": "next"})
        rollout = await client.post(
            "/v1/realtime/batch_step", json={"expected_policy_version": "7", "items": [{"robot_obs": {}}]}
        )
    abort.assert_called_once_with()
    assert response.status_code == 200
    assert response.json()["weight_version"] == "7"
    assert (response.json()["outcome"], rollout.status_code) == ("RELOAD_REQUIRED", 503)
    submit.assert_not_awaited()
