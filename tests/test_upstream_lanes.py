"""The Mind answers through an upstream lane when it runs no model itself.

2026-11-11, a 16 GB Mac (hollow client): J-Prime's chat endpoint answered 503
-- "Hollow client mode active but no GCP endpoint configured" -- so the Body
had no Mind to ask and called providers itself; with its local model parked
for memory pressure and its one cloud fallback out of credit, nothing
answered at all. The operator's decision: Doubleword is the primary model,
and it is the Mind's lane.
"""
from __future__ import annotations

import json

import pytest

from jarvis_prime.reasoning import doubleword_provider as dw
from jarvis_prime.serving import upstream_lanes as up
from tests.doubleword_fake import FakeChatEndpoint, chunk, serve

MESSAGES = [{"role": "user", "content": "Reply with the single word: ready"}]
CALL = up.ChatCall(messages=MESSAGES, model="jarvis-prime", max_tokens=32, temperature=0.0)
NAMES = ("DOUBLEWORD_API_KEY", "DOUBLEWORD_BASE_URL", "DOUBLEWORD_MODEL", "DOUBLEWORD_REASONING_EFFORT",
         "DOUBLEWORD_RT_SERVICE_TIER", "GCP_PRIME_ENDPOINT", "JARVIS_GCP_PRIME_ENDPOINT",
         up.LANES_ENV, up.PRIMARY_ENV)


@pytest.fixture(autouse=True)
async def _clean(monkeypatch):
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    dw._TIER_REJECTED.clear()
    yield
    await up.close()


@pytest.fixture
async def doubleword(monkeypatch):
    fake = FakeChatEndpoint()
    runner, base_url = await serve(fake)
    monkeypatch.setenv("DOUBLEWORD_API_KEY", "test-key")
    monkeypatch.setenv("DOUBLEWORD_BASE_URL", base_url)
    monkeypatch.setenv("DOUBLEWORD_MODEL", "fast-model")
    yield fake
    await runner.cleanup()


@pytest.fixture
async def gcp(monkeypatch):
    fake = FakeChatEndpoint()
    fake.script = [chunk(content="from "), chunk(content="gcp")]
    runner, base_url = await serve(fake)
    monkeypatch.setenv("GCP_PRIME_ENDPOINT", base_url[:-len("/v1")])
    yield fake
    await runner.cleanup()


# -- which lanes, in what order -------------------------------------------------------------

def test_nothing_configured_means_no_upstream():
    assert up.configured_lanes() == [] and up.any_configured() is False
    assert up.upstream_is_primary(hollow=True) is False


async def test_with_nothing_configured_the_refusal_says_what_to_set():
    with pytest.raises(up.UpstreamUnavailable) as caught:
        await up.complete(CALL)
    assert caught.value.configured is False
    assert "DOUBLEWORD_API_KEY" in str(caught.value) and "GCP_PRIME_ENDPOINT" in str(caught.value)


def test_doubleword_is_first_by_default_and_the_order_is_configuration(monkeypatch):
    assert up.lane_order() == ["doubleword", "gcp"]
    monkeypatch.setenv(up.LANES_ENV, " gcp , doubleword, gcp, carrier-pigeon ")
    assert up.lane_order() == ["gcp", "doubleword"]                 # unknown dropped, duplicates once


def test_upstream_is_primary_on_a_hollow_host_and_elsewhere_only_by_declaration(doubleword, monkeypatch):
    assert up.upstream_is_primary(hollow=True) is True
    assert up.upstream_is_primary(hollow=False) is False            # a GPU host keeps its own model
    monkeypatch.setenv(up.PRIMARY_ENV, "true")
    assert up.upstream_is_primary(hollow=False) is True


def test_status_names_the_lanes_and_never_a_credential(doubleword, monkeypatch):
    monkeypatch.setenv("DOUBLEWORD_API_KEY", "sk-very-secret-value")
    status = up.status()
    assert status["order"] == ["doubleword", "gcp"] and status["configured"] == ["doubleword"]
    assert status["lanes"][0]["model"] == "fast-model"
    assert "sk-very-secret-value" not in json.dumps(status)


# -- answering ---------------------------------------------------------------------------------

async def test_doubleword_answers_as_a_chat_completion(doubleword):
    answer = await up.complete(CALL)
    assert answer["object"] == "chat.completion"
    assert answer["choices"][0]["message"] == {"role": "assistant", "content": "ready",
                                               "reasoning_content": "thinking"}
    assert answer["usage"] == {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
    assert answer["x_jarvis_routing"]["lane"] == "doubleword" and answer["model"] == "served-model"


async def test_jarvis_prime_is_the_mind_not_a_model_name(doubleword):
    """The Body asks for "jarvis-prime"; the Mind picks its configured model.
    A request that names a provider model (org/name) is honoured."""
    await up.complete(CALL)
    await up.complete(up.ChatCall(messages=MESSAGES, model="zai-org/GLM-5.3"))
    assert [r["model"] for r in doubleword.requests] == ["fast-model", "zai-org/GLM-5.3"]
    assert doubleword.requests[0]["max_tokens"] == 32 and doubleword.requests[0]["temperature"] == 0.0


async def test_it_streams_as_server_sent_events(doubleword):
    lane, chunks = await up.open_stream(CALL)
    body = b"".join([part async for part in up.sse(chunks)]).decode()
    events = [line[len("data: "):] for line in body.split("\n\n") if line]
    assert lane == "doubleword" and events[-1] == "[DONE]"
    deltas = [json.loads(e)["choices"][0]["delta"] for e in events[:-1] if json.loads(e)["choices"]]
    assert deltas == [{"reasoning_content": "thinking"}, {"content": "rea"}, {"content": "dy"}]


# -- fallback: before the first chunk, never after ------------------------------------------------

async def test_a_lane_that_fails_before_its_first_chunk_gives_way_to_the_next(doubleword, gcp):
    doubleword.status = 402                                          # out of credit
    answer = await up.complete(CALL)
    assert answer["choices"][0]["message"]["content"] == "from gcp"
    assert answer["x_jarvis_routing"]["lane"] == "gcp"
    assert len(doubleword.requests) == 1 and len(gcp.requests) == 1
    assert gcp.requests[0]["stream"] is True and gcp.requests[0]["model"] == "jarvis-prime"


async def test_when_every_lane_fails_the_refusal_says_what_each_one_said(doubleword, gcp):
    doubleword.status, gcp.status = 402, 500
    with pytest.raises(up.UpstreamUnavailable) as caught:
        await up.complete(CALL)
    assert [f.lane for f in caught.value.faults] == ["doubleword", "gcp"]
    assert [f.status for f in caught.value.faults] == [402, 500] and caught.value.configured is True


async def test_after_the_first_chunk_the_answer_is_committed_and_a_fault_ends_it(doubleword, gcp):
    doubleword.script = [chunk(content="The capital"), {"error": {"message": "upstream overloaded"}}]
    lane, chunks = await up.open_stream(CALL)
    seen = [c async for c in chunks]
    assert lane == "doubleword" and seen[0]["choices"][0]["delta"] == {"content": "The capital"}
    assert seen[-1]["error"]["type"] == "upstream_fault" and "overloaded" in seen[-1]["error"]["message"]
    assert gcp.requests == []                                        # not restarted on another lane

    doubleword.requests.clear()
    with pytest.raises(up.UpstreamUnavailable, match="overloaded"):
        await up.complete(CALL)                                      # a whole answer: half of one is none


async def test_an_empty_stream_is_a_fault_not_an_empty_answer(doubleword, gcp):
    doubleword.script = []
    answer = await up.complete(CALL)
    assert answer["x_jarvis_routing"]["lane"] == "gcp"


async def test_the_declared_order_decides_who_is_asked_first(doubleword, gcp, monkeypatch):
    monkeypatch.setenv(up.LANES_ENV, "gcp,doubleword")
    answer = await up.complete(CALL)
    assert answer["x_jarvis_routing"]["lane"] == "gcp" and doubleword.requests == []


# -- a call that carries an image ------------------------------------------------------------
#
# 2026-11-11: "check my gpu" -- JARVIS could not look at the screen. The Body's
# vision client asks the Mind; the Mind's chat endpoint took text only, and
# nothing in the Mind knew which model can see.

IMAGE = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
SEEN = [{"role": "user", "content": [IMAGE, {"type": "text", "text": "What is on the screen?"}]}]
LOOK = up.ChatCall(messages=SEEN, model="jarvis-prime", max_tokens=64, temperature=0.0)
VISION_NAMES = (up.VISION_MODEL_ENV, up.VISION_GRID_ENV, "DOUBLEWORD_VISION_REASONING_EFFORT", up.PAID_LANES_ENV,
                up.VISION_ROLES_ENV)


@pytest.fixture(autouse=True)
def _no_vision_settings(monkeypatch):
    for name in VISION_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_a_call_knows_whether_it_carries_an_image():
    assert LOOK.has_images is True and CALL.has_images is False
    assert up.ChatCall(messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}]).has_images is False
    assert up.ChatCall(messages=[{"role": "user", "content": [{"type": "input_image", "image_url": "x"}]}]).has_images


async def test_an_image_call_is_answered_by_the_vision_model_with_the_image_intact(doubleword, monkeypatch):
    monkeypatch.setenv(up.VISION_MODEL_ENV, "org/sees-things")
    monkeypatch.setenv(up.VISION_GRID_ENV, "1000")
    monkeypatch.setenv("DOUBLEWORD_REASONING_EFFORT", "none")          # the TEXT model's setting
    answer = await up.complete(LOOK)
    (body,) = doubleword.requests
    assert body["model"] == "org/sees-things" and body["messages"] == SEEN
    assert "reasoning_effort" not in body                              # not the vision model's
    assert answer["x_jarvis_routing"]["vision"] is True
    assert answer["x_jarvis_routing"]["coordinate_grid"] == 1000

    await up.complete(CALL)                                            # text still goes to the text model
    assert doubleword.requests[1]["model"] == "fast-model" and doubleword.requests[1]["reasoning_effort"] == "none"


async def test_the_vision_models_own_reasoning_setting_is_sent_when_declared(doubleword, monkeypatch):
    monkeypatch.setenv(up.VISION_MODEL_ENV, "org/sees-things")
    monkeypatch.setenv("DOUBLEWORD_VISION_REASONING_EFFORT", "low")
    await up.complete(LOOK)
    assert doubleword.requests[0]["reasoning_effort"] == "low"


async def test_an_image_is_never_sent_to_a_model_that_cannot_see(doubleword, gcp):
    """No vision model declared: the lane refuses before any request, and the
    next lane (a full J-Prime, which decides for itself) is asked."""
    answer = await up.complete(LOOK)
    assert doubleword.requests == [] and answer["x_jarvis_routing"]["lane"] == "gcp"
    assert gcp.requests[0]["messages"] == SEEN
    assert "vision" not in answer["x_jarvis_routing"]


async def test_with_no_lane_that_sees_the_refusal_says_what_to_set(doubleword):
    with pytest.raises(up.UpstreamUnavailable) as caught:
        await up.complete(LOOK)
    assert up.VISION_MODEL_ENV in str(caught.value) and doubleword.requests == []


async def test_a_request_that_names_a_model_is_honoured_for_an_image_too(doubleword, monkeypatch):
    monkeypatch.setenv(up.VISION_GRID_ENV, "1000")
    answer = await up.complete(up.ChatCall(messages=SEEN, model="other-org/other-eyes"))
    assert doubleword.requests[0]["model"] == "other-org/other-eyes"
    assert "coordinate_grid" not in answer["x_jarvis_routing"]         # the declared grid is the Mind's model's


@pytest.mark.parametrize("raw, grid", [("1000", 1000), ("", None), ("pixels", None), ("0", None), ("-5", None)])
def test_the_coordinate_grid_is_a_declared_property_of_the_model(doubleword, monkeypatch, raw, grid):
    monkeypatch.setenv(up.VISION_MODEL_ENV, "org/sees-things")
    monkeypatch.setenv(up.VISION_GRID_ENV, raw)
    lane = up.configured_lanes()[0]
    assert lane.coordinate_grid() == grid and lane.facts_for(LOOK) == {
        "vision": True, "coordinate_grid": grid, "vision_role": up.DEFAULT_VISION_ROLE, "vision_model": "org/sees-things"}
    assert lane.facts_for(CALL) == {}


def test_status_says_whether_the_mind_can_see(doubleword, monkeypatch):
    assert up.status()["vision"] is False and up.status()["lanes"][0]["vision_model"] is None
    monkeypatch.setenv(up.VISION_MODEL_ENV, "org/sees-things")
    status = up.status()
    assert status["vision"] is True and status["lanes"][0]["vision_model"] == "org/sees-things"


# -- the spending switch is enforced where the money is spent -----------------------------------

def test_the_paid_lane_is_off_when_the_operator_says_so(doubleword, monkeypatch):
    assert [lane.name for lane in up.configured_lanes()] == ["doubleword"]          # unset is on
    monkeypatch.setenv(up.PAID_LANES_ENV, "false")
    assert up.configured_lanes() == [] and up.upstream_is_primary(hollow=True) is False
    lane = up.status()["lanes"][0]
    assert lane["configured"] is False and up.PAID_LANES_ENV in lane["why"]
    monkeypatch.setenv(up.PAID_LANES_ENV, "TRUE")
    assert up.any_configured() is True
    monkeypatch.setenv(up.PAID_LANES_ENV, "maybe")                                  # a typo is not "off"
    assert up.any_configured() is True


async def test_switched_off_nothing_is_spent_and_a_self_hosted_lane_still_answers(doubleword, gcp, monkeypatch):
    monkeypatch.setenv(up.PAID_LANES_ENV, "0")
    answer = await up.complete(CALL)
    assert doubleword.requests == [] and answer["x_jarvis_routing"]["lane"] == "gcp"


def test_a_lane_with_no_key_says_that_not_the_switch(monkeypatch):
    monkeypatch.setenv(up.PAID_LANES_ENV, "false")
    assert "DOUBLEWORD_API_KEY" in up.status()["lanes"][0]["why"]


def test_the_chat_endpoint_takes_content_parts_and_sends_image_calls_to_the_lanes():
    """The request model and the routing live inside the server's app
    factory; what they must say is pinned in its source."""
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "run_server.py").read_text()
    assert "content: Union[str, List[Dict[str, Any]]]" in source
    route = source.index("async def chat_completions(request: ChatRequest):")
    images = source.index("any(isinstance(m.content, list) for m in request.messages)", route)
    upstream = source.index("return await _answer_upstream(request)", images)
    local = source.index("_v241_task_type = None", route)
    assert images < upstream < local                                   # before the local model is asked


# -- the vision roster: each model for what it does best (2026-11-15) ---------------------------------------

ROLES = {"look": {"model": "org/quick-eyes", "grid": 1000, "reasoning_effort": "none"},
         "locate": {"model": "org/sharp-eyes", "grid": 1000, "reasoning_effort": "none"}}


def _roles(monkeypatch, roles=ROLES):
    import json as _json
    monkeypatch.setenv(up.VISION_MODEL_ENV, "org/sees-things")
    monkeypatch.setenv(up.VISION_GRID_ENV, "1000")
    monkeypatch.setenv(up.VISION_ROLES_ENV, roles if isinstance(roles, str) else _json.dumps(roles))


def _asked(role=None, model=""):
    return up.ChatCall(messages=SEEN, model=model, metadata={up.VISION_ROLE_KEY: role} if role else {})


@pytest.mark.parametrize("role, model", [("locate", "org/sharp-eyes"), ("look", "org/quick-eyes"),
                                         (None, "org/sees-things"), ("no-such-role", "org/sees-things")])
async def test_an_image_call_is_answered_by_its_roles_model_with_that_models_own_settings(
        doubleword, monkeypatch, role, model):
    _roles(monkeypatch)
    answer = await up.complete(_asked(role))
    body = doubleword.requests[0]
    assert body["model"] == model
    routing = answer["x_jarvis_routing"]
    assert routing["vision_model"] == model and routing["coordinate_grid"] == 1000
    if model != "org/sees-things":
        assert body["reasoning_effort"] == "none" and routing["vision_role"] == role
    else:
        assert "reasoning_effort" not in body                         # the default declares none here


async def test_a_call_naming_a_roster_model_gets_that_models_properties(doubleword, monkeypatch):
    _roles(monkeypatch)
    answer = await up.complete(_asked(model="org/sharp-eyes"))
    assert doubleword.requests[0]["reasoning_effort"] == "none"
    assert answer["x_jarvis_routing"]["coordinate_grid"] == 1000 and answer["x_jarvis_routing"]["vision_role"] == "locate"


@pytest.mark.parametrize("raw", ["not json", '{"locate": {"model": "no-org"}}', '["locate"]'])
def test_a_roster_that_cannot_be_read_leaves_only_the_default(monkeypatch, raw):
    _roles(monkeypatch, raw)
    assert set(up.vision_roster()) == {up.DEFAULT_VISION_ROLE}


def test_status_lists_the_vision_roles_and_a_roster_alone_can_see(doubleword, monkeypatch):
    import json as _json
    monkeypatch.setenv(up.VISION_ROLES_ENV, _json.dumps(ROLES))
    status = up.status()
    assert status["vision"] is True
    assert status["lanes"][0]["vision_roles"] == {"look": "org/quick-eyes", "locate": "org/sharp-eyes"}
