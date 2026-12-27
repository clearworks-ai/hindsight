"""Provider quota reset windows defer worker retries instead of failing retains."""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import APIStatusError
from pydantic import BaseModel

from hindsight_api.engine.llm_interface import ProviderRateLimitResetError
from hindsight_api.engine.providers import openai_compatible_llm as provider_module
from hindsight_api.engine.providers.openai_compatible_llm import OpenAICompatibleLLM
from hindsight_api.extensions.llm_request import LLMRequestOverrides, _overrides_ctx


class _QueuedResponse(BaseModel):
    value: str


def _llm(
    *,
    provider: str = "zai",
    model: str = "glm-5-turbo",
    api_key: str = "test",
    base_url: str = "https://example.com/v1",
    default_headers: dict[str, str] | None = None,
) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        default_headers=default_headers,
    )


@pytest.fixture(autouse=True)
def _isolate_process_cooldowns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        provider_module, "_PROVIDER_RETRY_AFTER_COOLDOWN", provider_module._ProviderRetryAfterCooldown()
    )


def _usage_limit_error(reset_at: str) -> APIStatusError:
    body = {
        "code": "1308",
        "message": f"Usage limit reached for 5 hour. Your limit will reset at {reset_at}",
    }
    response = MagicMock()
    response.status_code = 429
    response.text = '{"code": "1308", "message": "usage limit"}'
    response.headers = {}
    return APIStatusError("rate limited", response=response, body=body)


def _short_retry_after_error() -> APIStatusError:
    response = MagicMock()
    response.status_code = 429
    response.text = '{"code": "rate_limit", "message": "retry shortly"}'
    response.headers = {"retry-after": "30"}
    return APIStatusError("rate limited", response=response, body={"message": "retry shortly"})


def _retry_after_error(status_code: int, retry_after: str | None) -> APIStatusError:
    response = MagicMock()
    response.status_code = status_code
    response.text = '{"error":{"code":"auth_unavailable"}}'
    response.headers = {"retry-after": retry_after} if retry_after is not None else {}
    return APIStatusError("provider unavailable", response=response, body={"code": "auth_unavailable"})


@pytest.mark.asyncio
async def test_long_retry_after_503_defers_and_shares_provider_cooldown() -> None:
    llm = _llm()
    create = AsyncMock(side_effect=_retry_after_error(503, "13000"))
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    with patch(
        "hindsight_api.engine.providers.openai_compatible_llm.asyncio.sleep",
        new_callable=AsyncMock,
    ) as sleep:
        with pytest.raises(ProviderRateLimitResetError) as first:
            await llm.call(
                messages=[{"role": "user", "content": "x"}],
                scope="retain_extract_facts",
                max_retries=2,
                max_backoff=60,
            )

        with pytest.raises(ProviderRateLimitResetError) as second:
            await llm.call(
                messages=[{"role": "user", "content": "y"}],
                scope="retain_extract_facts",
                max_retries=2,
                max_backoff=60,
            )

    assert create.await_count == 1
    sleep.assert_not_awaited()
    assert first.value.retry_at == second.value.retry_at
    assert abs((first.value.retry_at - datetime.now(UTC)).total_seconds() - 13000) < 1


@pytest.mark.asyncio
async def test_long_retry_after_503_is_shared_across_equivalent_provider_instances() -> None:
    first_llm = _llm(default_headers={"X-Account": "shared-account"})
    second_llm = _llm(default_headers={"x-account": "shared-account"})
    first_create = AsyncMock(side_effect=_retry_after_error(503, "13000"))
    second_create = AsyncMock(side_effect=_retry_after_error(503, "13000"))
    first_llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=first_create)))
    second_llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=second_create)))

    with pytest.raises(ProviderRateLimitResetError) as first:
        await first_llm.call(messages=[{"role": "user", "content": "x"}], scope="retain")

    with pytest.raises(ProviderRateLimitResetError) as second:
        await second_llm.call(messages=[{"role": "user", "content": "y"}], scope="consolidation")

    assert first_create.await_count == 1
    assert second_create.await_count == 0
    assert first.value.retry_at == second.value.retry_at


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "peer_options",
    [
        {"provider": "openai"},
        {"model": "other-model"},
        {"api_key": "other-account"},
        {"base_url": "https://example.com/other?deployment=one"},
        {"base_url": "https://example.com/v1?deployment=two"},
        {"default_headers": {"X-Account": "other-account"}},
    ],
)
async def test_long_retry_after_503_does_not_block_a_distinct_provider_target(peer_options: dict[str, object]) -> None:
    first_llm = _llm(api_key="account-a", base_url="https://example.com/v1?deployment=one")
    target_options: dict[str, object] = {
        "api_key": "account-a",
        "base_url": "https://example.com/v1?deployment=one",
    }
    target_options.update(peer_options)
    peer_llm = _llm(**target_options)
    first_create = AsyncMock(side_effect=_retry_after_error(503, "13000"))
    peer_create = AsyncMock(side_effect=_retry_after_error(503, "14000"))
    first_llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=first_create)))
    peer_llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=peer_create)))

    with pytest.raises(ProviderRateLimitResetError):
        await first_llm.call(messages=[{"role": "user", "content": "x"}])
    with pytest.raises(ProviderRateLimitResetError) as peer_error:
        await peer_llm.call(messages=[{"role": "user", "content": "y"}])

    assert first_create.await_count == 1
    assert peer_create.await_count == 1
    assert abs((peer_error.value.retry_at - datetime.now(UTC)).total_seconds() - 14000) < 1


@pytest.mark.asyncio
async def test_request_overrides_isolate_api_keys_and_account_headers() -> None:
    llm = _llm(api_key="account-a")
    create = AsyncMock(
        side_effect=[
            _retry_after_error(503, "13000"),
            _retry_after_error(503, "14000"),
            _retry_after_error(503, "15000"),
        ]
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client.with_options = lambda **_: client
    llm._client = client

    with pytest.raises(ProviderRateLimitResetError) as first:
        await llm.call(messages=[{"role": "user", "content": "account a"}])

    key_token = _overrides_ctx.set(LLMRequestOverrides(api_key="account-b"))
    try:
        with pytest.raises(ProviderRateLimitResetError) as second:
            await llm.call(messages=[{"role": "user", "content": "account b"}])
    finally:
        _overrides_ctx.reset(key_token)

    header_token = _overrides_ctx.set(LLMRequestOverrides(headers={"X-Account": "account-c"}))
    try:
        with pytest.raises(ProviderRateLimitResetError) as third:
            await llm.call(messages=[{"role": "user", "content": "account c"}])
    finally:
        _overrides_ctx.reset(header_token)

    with pytest.raises(ProviderRateLimitResetError) as same_account:
        await llm.call(messages=[{"role": "user", "content": "account a again"}])

    assert create.await_count == 3
    assert first.value.retry_at == same_account.value.retry_at
    assert first.value.retry_at < second.value.retry_at < third.value.retry_at


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", [None, _QueuedResponse])
async def test_queued_attempt_rechecks_cooldown_after_acquiring_permit(response_format: type[BaseModel] | None) -> None:
    queued_llm = _llm(api_key="queued-account")
    publishing_llm = _llm(api_key="queued-account")
    queued_create = AsyncMock()
    publishing_create = AsyncMock(side_effect=_retry_after_error(503, "13000"))
    queued_llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=queued_create)))
    publishing_llm._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=publishing_create))
    )
    permit_requested = asyncio.Event()
    permit_released = asyncio.Event()

    @asynccontextmanager
    async def queued_permit():
        permit_requested.set()
        await permit_released.wait()
        yield

    queued_call = asyncio.create_task(
        queued_llm.call(
            messages=[{"role": "user", "content": "queued"}],
            response_format=response_format,
            attempt_context=queued_permit,
        )
    )
    await permit_requested.wait()
    try:
        with pytest.raises(ProviderRateLimitResetError) as published:
            await publishing_llm.call(messages=[{"role": "user", "content": "publish"}])
    finally:
        permit_released.set()

    with pytest.raises(ProviderRateLimitResetError) as queued:
        await queued_call

    assert publishing_create.await_count == 1
    assert queued_create.await_count == 0
    assert queued.value.retry_at == published.value.retry_at


@pytest.mark.asyncio
async def test_retry_that_wakes_during_cooldown_does_not_send_again() -> None:
    retrying_llm = _llm(api_key="retrying-account")
    publishing_llm = _llm(api_key="retrying-account")
    retrying_create = AsyncMock(side_effect=_retry_after_error(500, None))
    publishing_create = AsyncMock(side_effect=_retry_after_error(503, "13000"))
    retrying_llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=retrying_create)))
    publishing_llm._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=publishing_create))
    )
    sleeping = asyncio.Event()
    wake_retry = asyncio.Event()

    async def controlled_sleep(_seconds: float) -> None:
        sleeping.set()
        await wake_retry.wait()

    retry = asyncio.create_task(retrying_llm.call(messages=[{"role": "user", "content": "retry"}], max_retries=1))
    with patch.object(provider_module.asyncio, "sleep", new=controlled_sleep):
        await sleeping.wait()
        with pytest.raises(ProviderRateLimitResetError):
            await publishing_llm.call(messages=[{"role": "user", "content": "publish"}])
        wake_retry.set()
        with pytest.raises(ProviderRateLimitResetError):
            await retry

    assert retrying_create.await_count == 1
    assert publishing_create.await_count == 1


@pytest.mark.asyncio
async def test_long_retry_after_503_reaches_worker_defer_operation() -> None:
    from hindsight_api.engine.memory_engine import MemoryEngine
    from hindsight_api.worker.exceptions import DeferOperation

    llm = _llm()
    create = AsyncMock(side_effect=_retry_after_error(503, "13000"))
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    memory = object.__new__(MemoryEngine)
    memory._audit_logger = None

    async def retain_with_provider_error(_task_dict: dict[str, object]) -> None:
        await llm.call(
            messages=[{"role": "user", "content": "x"}],
            scope="retain_extract_facts",
            max_retries=2,
            max_backoff=60,
        )

    memory._handle_batch_retain = retain_with_provider_error

    with (
        patch(
            "hindsight_api.engine.providers.openai_compatible_llm.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep,
        pytest.raises(DeferOperation) as exc_info,
    ):
        await memory._dispatch_task(
            {"type": "batch_retain", "bank_id": "test-bank"},
            "batch_retain",
            None,
            None,
        )

    assert create.await_count == 1
    sleep.assert_not_awaited()
    assert abs((exc_info.value.exec_date - datetime.now(UTC)).total_seconds() - 13000) < 1


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_after", [None, "soon", "Infinity", "NaN", "-2", "1e300"])
async def test_missing_or_invalid_retry_after_503_uses_normal_retry_loop(retry_after: str | None) -> None:
    llm = _llm()
    create = AsyncMock(side_effect=_retry_after_error(503, retry_after))
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    with (
        patch(
            "hindsight_api.engine.providers.openai_compatible_llm.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep,
        pytest.raises(APIStatusError),
    ):
        await llm.call(
            messages=[{"role": "user", "content": "x"}],
            scope="retain_extract_facts",
            max_retries=2,
            max_backoff=60,
        )

    assert create.await_count == 3
    assert sleep.await_count == 2


@pytest.mark.asyncio
async def test_short_retry_after_503_defers_instead_of_retrying_early() -> None:
    llm = _llm(api_key="short-503-account")
    create = AsyncMock(side_effect=_retry_after_error(503, "1"))
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    with (
        patch(
            "hindsight_api.engine.providers.openai_compatible_llm.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep,
        pytest.raises(ProviderRateLimitResetError) as exc_info,
    ):
        await llm.call(messages=[{"role": "user", "content": "x"}], max_retries=2, max_backoff=60)

    assert create.await_count == 1
    sleep.assert_not_awaited()
    assert 0 < (exc_info.value.retry_at - datetime.now(UTC)).total_seconds() <= 1


@pytest.mark.asyncio
async def test_future_http_date_retry_after_503_defers() -> None:
    retry_at = (datetime.now(UTC) + timedelta(hours=1)).replace(microsecond=0)
    llm = _llm(api_key="http-date-account")
    create = AsyncMock(side_effect=_retry_after_error(503, retry_at.strftime("%a, %d %b %Y %H:%M:%S GMT")))
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    with pytest.raises(ProviderRateLimitResetError) as exc_info:
        await llm.call(messages=[{"role": "user", "content": "x"}], max_retries=2)

    assert create.await_count == 1
    assert exc_info.value.retry_at == retry_at


@pytest.mark.asyncio
async def test_usage_limit_429_with_reset_defers_without_inner_retry() -> None:
    llm = _llm()
    reset_at = (datetime.now(UTC) + timedelta(hours=5)).replace(microsecond=0)
    create = AsyncMock(side_effect=_usage_limit_error(reset_at.isoformat().replace("+00:00", "Z")))
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    with patch(
        "hindsight_api.engine.providers.openai_compatible_llm.asyncio.sleep",
        new_callable=AsyncMock,
    ) as sleep:
        with pytest.raises(ProviderRateLimitResetError) as exc_info:
            await llm.call(
                messages=[{"role": "user", "content": "x"}],
                scope="retain_extract_facts",
                max_retries=2,
            )

    assert create.await_count == 1
    sleep.assert_not_awaited()
    assert abs((exc_info.value.retry_at - reset_at).total_seconds()) < 1
    assert "Provider quota exhausted" in str(exc_info.value)


@pytest.mark.asyncio
async def test_short_retry_after_429_uses_normal_retry_loop() -> None:
    llm = _llm()
    create = AsyncMock(side_effect=_short_retry_after_error())
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    with patch(
        "hindsight_api.engine.providers.openai_compatible_llm.asyncio.sleep",
        new_callable=AsyncMock,
    ) as sleep:
        with pytest.raises(APIStatusError):
            await llm.call(
                messages=[{"role": "user", "content": "x"}],
                scope="retain_extract_facts",
                max_retries=2,
                max_backoff=60,
            )

    assert create.await_count == 3
    assert sleep.await_count == 2
    assert all(call.args[0] >= 29.9 for call in sleep.await_args_list)


def test_retry_after_cooldown_keeps_longer_in_flight_deadline_and_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(provider_module.time, "monotonic", lambda: now[0])
    cooldown = provider_module._ProviderRetryAfterCooldown()
    key = provider_module._provider_retry_after_key(
        provider="zai",
        endpoint="https://example.com/v1?deployment=private",
        model="glm-5-turbo",
        api_key="never-store-this-key",
        default_headers={"X-Account": "private-account"},
    )
    longer = datetime.now(UTC) + timedelta(seconds=13000)

    cooldown.record(key, longer)
    cooldown.record(key, datetime.now(UTC) + timedelta(seconds=7000))
    with pytest.raises(ProviderRateLimitResetError) as active:
        cooldown.raise_if_active(key, provider="zai", model="glm-5-turbo", scope="retain")

    assert active.value.retry_at == longer
    assert "never-store-this-key" not in key
    assert "private-account" not in key
    assert "never-store-this-key" not in str(active.value)
    assert "private-account" not in str(active.value)
    now[0] += 13001
    cooldown.raise_if_active(key, provider="zai", model="glm-5-turbo", scope="retain")


def test_retry_after_cooldown_has_a_finite_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(provider_module.time, "monotonic", lambda: now[0])
    cooldown = provider_module._ProviderRetryAfterCooldown()
    retry_at = datetime.now(UTC) + timedelta(seconds=13000)

    for index in range(provider_module._MAX_PROVIDER_RETRY_AFTER_PAUSES + 1):
        cooldown.record(f"target-{index}", retry_at)

    assert len(cooldown._pauses) == provider_module._MAX_PROVIDER_RETRY_AFTER_PAUSES
    with pytest.raises(ProviderRateLimitResetError):
        cooldown.raise_if_active("target-1", provider="zai", model="glm-5-turbo", scope="retain")
    cooldown.raise_if_active("target-0", provider="zai", model="glm-5-turbo", scope="retain")


@pytest.mark.asyncio
async def test_extract_facts_from_text_preserves_provider_quota_reset(monkeypatch) -> None:
    from hindsight_api.engine.retain import fact_extraction

    retry_at = (datetime.now(UTC) + timedelta(hours=2)).replace(microsecond=0)

    async def quota_limited_chunk(**_: object) -> None:
        raise ProviderRateLimitResetError(retry_at=retry_at, message="quota resets later")

    monkeypatch.setattr(fact_extraction, "_extract_facts_with_auto_split", quota_limited_chunk)

    with pytest.raises(ProviderRateLimitResetError) as exc_info:
        await fact_extraction.extract_facts_from_text(
            text="Alice moved to Berlin.",
            event_date=None,
            llm_config=object(),
            agent_name="TestAgent",
            # Handed in ready-made so the stub config only needs the chunking
            # fields: what is under test is how the chunk error propagates, and
            # building the real prompt would drag in every extraction setting.
            extraction_prompt=fact_extraction.ExtractionPrompt(
                system_prompt="", response_schema=fact_extraction.FactExtractionResponse
            ),
            config=SimpleNamespace(
                retain_chunk_size=1000,
                retain_structured_chunk_size=None,
                retain_chunk_context_tokens=0,
                # Chunking budgets the image-aware splitter reads; this body
                # carries no images, so the values only have to exist.
                retain_max_attachments_per_chunk=8,
            ),
        )

    assert exc_info.value.retry_at == retry_at
    assert "Fact extraction deferred by provider quota" in str(exc_info.value)
