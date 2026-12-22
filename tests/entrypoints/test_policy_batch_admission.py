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
from vllm_omni.inputs.data import PolicyRolloutBusyError
from vllm_omni.lora.weight_transfer import MergedLoRAIPCWeightTransferEngine
from vllm_omni.worker.base import OmniGPUWorkerBase

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _policy_client(engine):
    app = FastAPI()
    app.include_router(router)
    app.include_router(weight_router)
    app.state.engine_client = engine
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
async def test_version_reuse_after_write_requires_recovery():
    submit = AsyncMock()
    engine = get_async_omni_instance(fake_add_request=submit)
    engine._policy_readers = 0
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="Pi05Pipeline")
    rpc = AsyncMock(return_value=[False])  # In-place writes cannot be rolled back.
    engine._weight_transfer_rpc = rpc
    async with _policy_client(engine) as client:
        await engine.start_weight_update("first")
        await engine.update_weights({})
        first = await engine.finish_weight_update("v1", "first")
        rpc.reset_mock()
        assert await engine.finish_weight_update("v1", "first") == first
        assert await engine.finish_weight_update(update_id="first") == first
        rpc.assert_not_awaited()

        await engine.start_weight_update("second")
        await engine.update_weights({})
        rpc.reset_mock()
        for session in ("second", "first"):
            result = await client.post("/finish_weight_update", json={"update_id": session, "weight_version": "v1"})
            assert result.status_code == 409
        rpc.assert_not_awaited()
        assert engine._active_update_id == "second"
        parked = asyncio.Event()
        engine._check_frontend_admission = parked.set
        body = {"expected_policy_version": "v1", "items": [{"robot_obs": {}}]}
        request = asyncio.create_task(client.post("/v1/realtime/batch_step", json=body))
        await asyncio.wait_for(parked.wait(), 5)
        assert not request.done()
        assert (await engine.abort_weight_update("second"))["outcome"] == "RELOAD_REQUIRED"
        assert (await asyncio.wait_for(request, 5)).status_code == 503
        submit.assert_not_awaited()


@pytest.mark.asyncio
async def test_version_reuse_rejects_history_and_skips_taken_auto_version():
    engine = get_async_omni_instance()
    engine._weight_transfer_rpc = AsyncMock()
    await engine.start_weight_update("first")
    await engine.update_weights({})
    await engine.finish_weight_update("2", "first")
    with pytest.raises(PolicyRolloutBusyError):
        await engine.finish_weight_update("3", "first")
    await engine.start_weight_update()
    await engine.update_weights({})
    with pytest.raises(PolicyRolloutBusyError):
        await engine.finish_weight_update("0")
    await engine.finish_weight_update("1")
    await engine.start_weight_update("last")
    await engine.update_weights({})
    with pytest.raises(PolicyRolloutBusyError):
        await engine.finish_weight_update("2", "last")
    assert (await engine.finish_weight_update(update_id="last"))["weight_version"] == "3"


@pytest.mark.asyncio
async def test_async_policy_version_resolved_at_admission():
    submit = AsyncMock()
    engine = get_async_omni_instance(fake_add_request=submit)
    engine._policy_readers = 0
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="Pi05Pipeline")
    engine.get_weight_version = AsyncMock(side_effect=["7", "8"])
    async with _policy_client(engine) as client:
        assert (await client.get("/v1/rl/capabilities")).json()["weight_version"] == "7"
        body = {"expected_policy_version": "7", "items": [{"robot_obs": {}}]}
        response = await client.post("/v1/realtime/batch_step", json=body)
    assert response.status_code == 409
    assert response.json()["actual_policy_version"] == "8"
    assert engine.get_weight_version.await_count == 2
    assert engine._policy_readers == 0
    submit.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancel_during_version_lookup_releases_reader():
    reading = asyncio.Event()

    async def get_version():
        reading.set()
        await asyncio.Event().wait()

    engine = get_async_omni_instance()
    engine._policy_readers = 0
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="Pi05Pipeline")
    engine.get_weight_version = get_version
    engine._weight_transfer_rpc = AsyncMock()
    async with _policy_client(engine) as client:
        body = {"items": [{"robot_obs": {}}]}
        request = asyncio.create_task(client.post("/v1/realtime/batch_step", json=body))
        await asyncio.wait_for(reading.wait(), 5)
        assert (await client.post("/start_weight_update", json={"update_id": "next"})).status_code == 409
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert (await client.post("/start_weight_update", json={"update_id": "next"})).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(("slots", "views"), [(3, 2), (3, 4), (3, 3), (2, 2)])
async def test_pi05_camera_slots_before_dispatch(slots, views):
    from vllm_omni.diffusion.models.pi.pi05.config import Pi05Config
    from vllm_omni.diffusion.models.pi.pi05.pipeline_pi05 import Pi05Pipeline

    pipeline = object.__new__(Pi05Pipeline)
    pipeline.config = Pi05Config(max_cameras=slots, image_resolution=(1, 1))
    pipeline.model = SimpleNamespace(action_horizon=1, action_dim=1, num_inference_steps=2)
    submit = AsyncMock()

    async def outputs(*args):
        yield SimpleNamespace(multimodal_output={"actions": [[1]]})

    engine = get_async_omni_instance(fake_add_request=submit)
    engine._policy_readers = 0
    engine._process_orchestrator_results = outputs
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = AsyncMock(return_value=pipeline.policy_rollout_spec())
    data = {
        "lang_tokens": [[1]],
        "lang_masks": [[True]],
        "images": [[[[[0]], [[0]], [[0]]]]] * views,
        "image_masks": [[i < 2] for i in range(views)],
    }
    async with _policy_client(engine) as client:
        response = await client.post("/v1/realtime/batch_step", json={"preprocessed_inputs": data})
    if views != slots:
        assert response.status_code == 400
        assert "camera slots" in response.text
        submit.assert_not_awaited()
    else:
        assert response.status_code == 200, response.text
        submit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("expected", ["7", None])
async def test_batch_step_checks_version_after_pause(expected):
    parked = asyncio.Event()
    versions = []

    async def submit(**kwargs):
        versions.append(await engine.get_weight_version())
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
        versions.append(await engine.get_weight_version())

    async def outputs(*args):
        yield SimpleNamespace(multimodal_output={"actions": [[1]]})

    engine = get_async_omni_instance(fake_add_request=submit)
    engine._weight_version = "7"
    engine._policy_readers = 0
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
async def test_lost_finish_reply_requires_full_checkpoint_on_committed_replica():
    from vllm_omni.diffusion.models.pi.pi05.pipeline_pi05 import Pi05Pipeline
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

    pipeline = object.__new__(Pi05Pipeline)
    pipeline._checkpoint_keys = {"a", "b"}
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = object.__new__(DiffusionModelRunner)
    worker.model_runner.pipeline = pipeline
    worker.weight_transfer_engine = Mock(spec=["reset_weight_update_target"])
    worker._weight_update_active = False
    engine = get_async_omni_instance()
    engine.engine.stage_configs = [SimpleNamespace(stage_type="diffusion")]
    engine._weight_transfer_stage_ids = lambda: [0]
    lost = True

    async def rpc(method, args, **kwargs):
        nonlocal lost
        result = getattr(worker, method)(*args)
        if method == "finish_weight_update" and lost:
            lost = False
            return [[result, {"error": "lost reply"}]]
        return [[result]]

    engine.collective_rpc = rpc
    for session, error in [("first", "lost reply"), ("incomplete", "tensors missing")]:
        await engine.start_weight_update(session)
        pipeline._reload_keys = {"a"}
        with pytest.raises(RuntimeError, match=error):
            await engine.finish_weight_update(update_id=session)
        assert engine._policy_reload_required
        assert await engine.get_weight_version() == "0"
    await engine.start_weight_update("full")
    pipeline._reload_keys = {"a", "b"}
    await engine.finish_weight_update(update_id="full")
    assert await engine.get_weight_version() == "1"
    assert not engine._policy_reload_required


@pytest.mark.asyncio
async def test_lost_abort_retried_before_next_start():
    engine = get_async_omni_instance()
    rpc = AsyncMock(side_effect=[[None], RuntimeError("chunk failed"), RuntimeError("abort lost"), [False], [None]])
    engine._weight_transfer_rpc = rpc
    await engine.start_weight_update("lost")
    with pytest.raises(PolicyRolloutBusyError):
        await engine.update_weights({"update_id": "foreign"})
    with pytest.raises(RuntimeError, match="chunk failed"):
        await engine.update_weights({})
    assert engine._policy_reload_required
    assert (await engine.abort_weight_update("lost"))["outcome"] == "RELOAD_REQUIRED"
    await engine.start_weight_update("next")
    assert [call.args for call in rpc.await_args_list[-2:]] == [
        ("abort_weight_update", ("lost",)),
        ("start_weight_update_with_id", ("next",)),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "distilled", "action_gen", "enabled"),
    [
        ("Cosmos3OmniDiffusersPipeline", False, True, True),
        ("Cosmos3OmniDiffusersPipeline", True, True, False),
        ("Cosmos3OmniDiffusersPipeline", False, False, False),
        ("Cosmos3MultiviewPipeline", False, True, False),
        ("Cosmos3NanoSimBimanualPipeline", False, True, False),
    ],
)
async def test_cosmos_policy_depends_on_loaded_checkpoint(model, distilled, action_gen, enabled):
    import torch

    from vllm_omni.diffusion.utils.pipeline_utils import resolve_pipeline_cls
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

    config = SimpleNamespace(model_class_name=model)
    pipeline = object.__new__(resolve_pipeline_cls(config))
    torch.nn.Module.__init__(pipeline)
    pipeline.is_distilled_model = distilled
    pipeline.transformer = SimpleNamespace(action_gen=action_gen)
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = object.__new__(DiffusionModelRunner)
    worker.model_runner.pipeline = pipeline
    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: config
    engine.engine.stage_configs = [SimpleNamespace(stage_type="diffusion", weight_transfer_config=None)]
    engine.collective_rpc = AsyncMock(return_value=[[worker.get_policy_rollout_spec()]])
    engine.generate = Mock(side_effect=AssertionError("unsupported model executed"))
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = engine
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        caps = (await client.get("/v1/rl/capabilities")).json()
        assert caps["eval"] is enabled
        if not enabled:
            result = await client.post("/v1/realtime/batch_step", json={"items": [{"robot_obs": {}}]})
            assert result.status_code == 422
            engine.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("lang_tokens", [[1.5]]),
        ("lang_masks", [[True, True]]),
        ("image_masks", [[False, True]]),
        ("images", []),
        ("images", [[[[[0.0]]]]]),
        ("noise", [[[0.0, 0.0]]]),
        ("noise", [[[float("inf")]]]),
        ("step_noises", [[[[0.0]]]]),
        ("sigmas", [-0.1, 0.0]),
        ("sigmas", [0.0, float("nan")]),
        ("sigmas", [[0.0]]),
    ],
)
async def test_bad_training_tensors_rejected_before_generate(key, bad):
    import msgpack

    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = AsyncMock(
        return_value={"action_shape": (1, 1), "image_resolution": (1, 1), "max_cameras": 1, "num_inference_steps": 2}
    )
    engine.generate = Mock(side_effect=AssertionError("invalid input executed"))
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = engine
    data = {"lang_tokens": [[1]], "lang_masks": [[True]], "images": [[[[[0]], [[0]], [[0]]]]], "image_masks": [[True]]}
    data[key] = bad
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/realtime/batch_step",
            content=msgpack.packb({"preprocessed_inputs": data}),
            headers={"Content-Type": "application/msgpack"},
        )
        assert response.status_code == 400
        assert key in response.text
        engine.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "evaluate", "train", "reload"),
    [(None, False, False, False), ("Pi05Pipeline", True, True, True), ("Gr00tN1d7Pipeline", True, False, False)],
)
async def test_capabilities_only_advertise_model_implementations(model, evaluate, train, reload):
    app = FastAPI()
    app.include_router(router)
    config = SimpleNamespace(model_class_name=model) if model else None
    app.state.engine_client = SimpleNamespace(
        get_diffusion_od_config=lambda: config,
        weight_transfer_enabled=True,
        get_weight_version=AsyncMock(return_value="0"),
    )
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
        assert await engine.get_weight_version() == "0"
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["start_weight_update_with_id", "update_weights", "finish_weight_update", "abort_weight_update"]
)
@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_failed_publication_does_not_wait_for_trainer_abort(failure, error):
    engine = get_async_omni_instance()
    engine._policy_readers = 0
    engine._policy_reload_required = failure == "finish_weight_update"
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="Pi05Pipeline")
    # One replica may have started before the other failed. Do not rely on
    # the trainer surviving long enough to submit a separate abort.
    active = set()
    failed = False

    async def rpc(method, args=()):
        nonlocal failed
        if method == "start_weight_update_with_id":
            assert not active
            active.add(0)
        if method == failure and not failed:
            failed = True
            raise error("lost reply")
        if method == "start_weight_update_with_id":
            active.add(1)
        if method == "abort_weight_update":
            assert args == ("broken",)
            active.clear()
            return [True, False]
        if method == "finish_weight_update":
            active.clear()
        return [None, None]

    engine._weight_transfer_rpc = rpc
    with pytest.raises(error, match="lost reply"):
        await engine.start_weight_update("broken")
        if failure == "abort_weight_update":
            await engine.abort_weight_update("broken")
        await engine.update_weights({})
        await engine.finish_weight_update("bad", "broken")

    assert await engine.get_weight_version() == "0"
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = engine
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await asyncio.wait_for(
            client.post("/v1/realtime/batch_step", json={"items": [{"robot_obs": {}}], "expected_policy_version": "0"}),
            2,
        )
        assert response.status_code == 503
    await engine.start_weight_update("recovery")
    await engine.update_weights({})
    await engine.finish_weight_update("1", "recovery")
    assert await engine.get_weight_version() == "1"
    assert not engine._policy_reload_required and not active


@pytest.mark.asyncio
@pytest.mark.parametrize("steps", [True, 2.5, 0, -1, "3"])
async def test_invalid_policy_steps_rejected_before_execution(steps):
    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="Pi05Pipeline")
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = engine
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/realtime/batch_step", json={"items": [{"robot_obs": {}}], "num_inference_steps": steps}
        )
    assert response.status_code == 400
    assert "num_inference_steps" in response.text
