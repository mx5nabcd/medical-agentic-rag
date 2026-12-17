"""두 시스템에서 사용하는 보충 문헌 유무별 선택지 확률 비교 (논문 3.4절)."""
import json
import math
import urllib.request
from functools import lru_cache

from schema import MedicalQuery, OptionDecision, RetrievedDocument


THRESHOLD = 20.0
SCORING_METHOD = f"option_ratio_v1_tau{THRESHOLD:g}"
# 같은 입력을 다른 배치에서 다시 계산할 때의 비교 허용 오차. 보정 임계값과 무관하다.
_PROBE_TOLERANCE = 0.25


def select_option(base: dict[str, float], context: dict[str, float]) -> OptionDecision:
    """문항 순서대로 받은 원래 로그확률 두 벌에서 b 또는 d를 고른다."""
    if len(base) < 2 or base.keys() != context.keys():
        raise ValueError("Both conditions must score the same set of at least two choices")
    for scores in (base, context):
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not -9999 < v <= 0
               for v in scores.values()):
            raise ValueError("Missing or invalid raw option log probability")
        if math.fsum(math.exp(v) for v in scores.values()) > 1.001:
            raise ValueError("Raw option probabilities exceed unit mass")

    # 두 조건 모두 문항에 제시된 순서로 동점을 처리한다.
    labels = tuple(base)
    d = max(labels, key=context.get)
    b = max(labels, key=base.get)
    if base[d] == base[b]:
        return OptionDecision(d, d, d, "agreement", base, context)

    if len(base) < 3:
        raise ValueError("Disagreement requires a third choice for the probability ratio")
    c = max((label for label in labels if label not in (b, d)), key=context.get)
    # R = p1(d) / (sqrt(p1(b)) + sqrt(p1(c)))**2.
    # 세 항 모두 문헌 포함 조건에서 가져온다. 작은 확률이 0으로 반올림되지 않게
    # 로그 공간에서 두 제곱근의 합을 구하고 임계값과 비교한다.
    x, y = context[b], context[c]
    log_denominator = max(x, y) + 2 * math.log1p(math.exp(-abs(x - y) / 2))
    log_ratio = context[d] - log_denominator
    choose_context = log_ratio > math.log(THRESHOLD)
    return OptionDecision(
        b, d, d if choose_context else b, "context" if choose_context else "base",
        base, context, alternative=c, log_ratio=log_ratio,
    )


def _messages(query: MedicalQuery, documents: list[RetrievedDocument]) -> list[dict]:
    labels = ", ".join(query.options)
    options = "\n".join(f"({k}) {v}" for k, v in query.options.items())
    stem = f"{query.question.strip()}\n\nOptions:\n{options}"
    if not stem.lower().strip().endswith("answer:"):
        stem += "\nAnswer:"
    evidence = "\n\n---\n\n".join(
        f"[{i}] Title: {doc.title or f'doc_{i}'}\n{doc.content.strip()}"
        for i, doc in enumerate(documents, 1)
    )
    return [
        {"role": "system", "content": (
            "Answer the multiple-choice question with only one option letter "
            f"({labels}). Do not include an explanation."
        )},
        {"role": "user", "content": f"Retrieved documents:\n{evidence}\n\n{stem}"},
    ]


def _post(host, endpoint, model, **payload):
    request = urllib.request.Request(
        host + endpoint,
        data=json.dumps({"model": model, **payload}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def _tokenize(host, model, **payload):
    response = _post(host, "/tokenize", model, add_special_tokens=False, **payload)
    tokens = response["tokens"]
    if (not tokens or response["count"] != len(tokens)
            or any(type(t) is not int or t < 0 for t in tokens)):
        raise ValueError("Invalid token sequence from vLLM")
    return tokens


@lru_cache(maxsize=64)
def _letter_id(host: str, model: str, label: str) -> int:
    """서빙 중인 모델의 토크나이저로 선택지 기호를 검증한다."""
    if len(label) != 1 or label not in "ABCDEFGHIJ":
        raise ValueError(f"Expected an uppercase choice A through J, got {label!r}")
    tokens = _tokenize(host, model, prompt=label)
    if len(tokens) != 1 or _post(host, "/detokenize", model, tokens=tokens)["prompt"] != label:
        raise ValueError(f"{label!r} must map to one exact token")
    return tokens[0]


def _completion(engine, host, prefix, allowed):
    result = _post(
        host, "/v1/completions", engine.model_name,
        prompt=prefix, allowed_token_ids=list(allowed.values()),
        temperature=0, max_tokens=1, logprobs=20, n=1, stream=False,
        add_special_tokens=False, return_token_ids=True, return_tokens_as_token_ids=True,
        top_k=-1, top_p=1, min_p=0, frequency_penalty=0, presence_penalty=0, repetition_penalty=1,
    )
    engine.record_usage(result.get("usage") or {})
    step, = result["choices"]
    letter = step["text"]
    if (step["prompt_token_ids"] != prefix or step["finish_reason"] not in ("length", "stop")
            or letter not in allowed or step["token_ids"] != [allowed[letter]]):
        raise ValueError("vLLM must return one valid option at the original answer position")
    lp = step["logprobs"]
    selected = f"token_id:{allowed[letter]}"
    scores, = lp["top_logprobs"]
    if (lp["tokens"] != [selected] or selected not in scores
            or lp["token_logprobs"] != [scores[selected]]):
        raise ValueError("Inconsistent vLLM token IDs or selected log probability")
    for key, score in scores.items():
        if (not key.startswith("token_id:") or not key[9:].isdecimal()
                or type(score) not in (int, float) or not math.isfinite(score) or score > 0):
            raise ValueError("Invalid vLLM raw log probability entry")
    # vLLM serializes masked -inf as -9999. It cannot serve as a measured score.
    return letter, {k: v for k, v in scores.items() if v > -9999}


def _measure(engine, host, messages, ids):
    prefix = _tokenize(host, engine.model_name, messages=messages, add_generation_prompt=True,
                       chat_template_kwargs={"enable_thinking": False})
    letter, raw = _completion(engine, host, prefix, ids)
    keys = {label: f"token_id:{tid}" for label, tid in ids.items()}
    if keys[letter] not in raw or raw.keys() <= set(keys.values()):
        raise ValueError("Expected unmasked scores. Check --logprobs-mode raw_logprobs")
    if any(raw.get(key, -math.inf) > raw[keys[letter]] for key in keys.values()):
        raise ValueError("Generated letter is inconsistent with greedy option scores")

    scores = {}
    for label, key in keys.items():
        if key in raw:
            scores[label] = raw[key]
            continue
        # 상위 20개 밖의 기호만 동일한 위치에서 다시 측정한다. 강제 출력은 답으로 쓰지 않는다.
        _, probe = _completion(engine, host, prefix, {label: ids[label]})
        if (key not in probe or probe[key] > raw[keys[letter]] + _PROBE_TOLERANCE
                or not any(abs(raw[t] - probe[t]) <= _PROBE_TOLERANCE for t in raw.keys() & probe.keys())):
            raise ValueError(f"Cannot verify unmasked log probability for {label!r}")
        scores[label] = probe[key]
    return scores


def score_options(query: MedicalQuery, documents: list[RetrievedDocument], engine) -> OptionDecision:
    """동일한 질문과 지시문에서 보충 문헌만 달리하여 두 답을 새로 구한다."""
    host = engine.url.removesuffix("/v1/chat/completions")
    ids = {k: _letter_id(host, engine.model_name, k) for k in query.options}
    if len(ids) < 2 or len(set(ids.values())) != len(ids):
        raise ValueError("Expected distinct single-token option labels")
    base = _measure(engine, host, _messages(query, []), ids)
    context = _measure(engine, host, _messages(query, documents), ids)
    return select_option(base, context)
