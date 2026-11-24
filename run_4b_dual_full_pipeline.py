#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the two-model medical QA system.

Each question is answered independently by MedGemma and Qwen. Their calls
run in sequence within a question, while workers process different questions
concurrently. Agreement finalizes the shared choice. Disagreement triggers
retrieval and Qwen's evidence-aware choice scoring.
"""

import json
import re
import time
import argparse
import urllib.request
import urllib.error
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from warnings import warn

from schema import MedicalQuery, RetrievedDocument
from retriever import MedRAGRetriever
from stages.stage2_conflict import STAGE2_RETRIEVAL_AGENT_DISPUTE_PROMPT
from stages.stage3_contrastive import (
    build_stem,
    compute_ppl_from_logprobs,
    apply_contrastive_decoding,
    HARMFUL_THRESHOLD,
    USEFUL_THRESHOLD,
    EVIDENCE_SEP
)


# ==============================================================================
# 1. 로깅 헬퍼 (콘솔 + 마스터 로그 동시 실시간 기록)
# ==============================================================================
class EvalLogger:
    def __init__(self, log_path: str):
        self.log_path = log_path
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()

    def log(self, msg: str):
        now_str = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{now_str}] {msg}"
        print(line, flush=True)
        with self.lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


# ==============================================================================
# 2. vLLM 클라이언트 (MedGemma 8000 & Qwen3 8001)
# ==============================================================================
class RobustVLLMClient:
    def __init__(
        self,
        model_name: str,
        host: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        chat_template_kwargs: Optional[Dict[str, Any]] = None
    ):
        self.model_name = model_name
        self.url = f"{host.rstrip('/')}/v1/chat/completions"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.chat_template_kwargs = chat_template_kwargs
        self.lock = Lock()
        self.prompt_tokens_used = 0
        self.eval_tokens_used = 0

    def generate(self, prompt: Any) -> str:
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs

        data = json.dumps(payload).encode("utf-8")
        last_err = None

        for attempt in range(1, 4):
            req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                    usage = result.get("usage", {})
                    with self.lock:
                        self.prompt_tokens_used += usage.get("prompt_tokens", 0)
                        self.eval_tokens_used += usage.get("completion_tokens", 0)
                    choices = result.get("choices", [])
                    return choices[0].get("message", {}).get("content", "").strip() if choices else ""
            except Exception as e:
                last_err = e
                if attempt < 3:
                    time.sleep(1.0 * attempt)
                    continue
        raise ConnectionError(f"vLLM 3회 실패 ({self.url}): {last_err}")

    def generate_with_logprobs(self, prompt: Any, top_logprobs: int = 5) -> dict:
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "logprobs": True,
            "top_logprobs": top_logprobs
        }
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs

        data = json.dumps(payload).encode("utf-8")
        last_err = None

        for attempt in range(1, 4):
            req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                    usage = result.get("usage", {})
                    with self.lock:
                        self.prompt_tokens_used += usage.get("prompt_tokens", 0)
                        self.eval_tokens_used += usage.get("completion_tokens", 0)
                    choices = result.get("choices", [])
                    if not choices:
                        return {"response": "", "logprobs": []}
                    content = choices[0].get("message", {}).get("content", "").strip()
                    logprobs_obj = choices[0].get("logprobs") or {}
                    return {"response": content, "logprobs": logprobs_obj.get("content", [])}
            except Exception as e:
                last_err = e
                if attempt < 3:
                    time.sleep(1.0 * attempt)
                    continue
        raise ConnectionError(f"vLLM logprobs 3회 실패 ({self.url}): {last_err}")


# ==============================================================================
# 3. 모델별 지시문 및 선택지 추출
# ==============================================================================
def find_option_in_text(text: str, options: Dict[str, str]) -> Optional[str]:
    """한 줄 또는 단락에서 선택지 기호 또는 선택지 본문을 찾는다."""
    if not text or not options:
        return None

    clean_text = text.strip()
    if not clean_text:
        return None

    # 1. 문두/첫 글자가 명확한 선택지로 시작하는 경우 (예: "C (진단명)", "(C)", "C.", "**C**", "C")
    head_match = re.match(r"^\s*[\*\(\[]*([A-J])(?:[\)\]\*\.\:\s]|$)", clean_text, re.IGNORECASE)
    if head_match:
        cand = head_match.group(1).upper()
        if cand in options:
            return cand

    # 2. 명시적 키워드 라벨 매칭: Option Letter: D, Option D, Choice D, Answer: D 등 (가장 앞선 위치 우선)
    matches = []
    label_pattern = rf"(?:Option\s*Letter|Option|Choice|Answer\s*(?:is|:)?)\s*[:\s]*\(?([A-J])\)?\b"
    for m in re.finditer(label_pattern, clean_text, re.IGNORECASE):
        cand = m.group(1).upper()
        if cand in options:
            matches.append((m.start(), cand))

    # 3. 괄호/기호 표기 매칭: (A), [A], **A**, **(A)** 등
    for opt_k in options.keys():
        patterns = [
            rf"\({opt_k}\)",
            rf"\[{opt_k}\]",
            rf"\*\*{opt_k}\*\*",
            rf"\*\*\({opt_k}\)\*\*",
            rf"\*\*{opt_k}\)",
            rf"\*\*{opt_k}\.\*?",
            rf"(?:^|[\s\*_#:])\(?{opt_k}\)?[\.\:\)](?:\s|\*|$)",
        ]
        for p in patterns:
            for m in re.finditer(p, clean_text, re.IGNORECASE):
                matches.append((m.start(), opt_k))

    if matches:
        matches.sort(key=lambda x: x[0])
        return matches[0][1]

    # 4. 옵션 본문 문장 직접 포함 검사
    for opt_k, opt_v in options.items():
        if opt_v and len(opt_v.strip()) > 8:
            clean_v = opt_v.strip().lower()
            if clean_v in clean_text.lower() or clean_v[:30] in clean_text.lower():
                return opt_k

    return None


def extract_option_choice(target_text: str, full_text: str, options: Dict[str, str]) -> str:
    """결론 부분을 우선 확인하고 선택지 기호나 본문을 추출한다."""
    if not options:
        return ""

    clean_target = target_text.strip()
    if not clean_target:
        clean_target = full_text.strip()
    if not clean_target:
        return ""

    # 0단계: target_text 첫 줄 자체가 단독 알파벳인 경우
    first_line = clean_target.splitlines()[0].strip().strip("()[]*.: \"'").upper()
    if first_line in options:
        return first_line

    # 1단계: target_text를 줄 단위로 분리 검사 (뒷줄 문장 간섭 완전 차단)
    for line in clean_target.splitlines():
        line_opt = find_option_in_text(line, options)
        if line_opt:
            return line_opt

    # 2단계: target_text 전체에 대해서도 검사
    whole_opt = find_option_in_text(clean_target, options)
    if whole_opt:
        return whole_opt

    # 3단계: 문두 단독 알파벳 확인
    first_token_match = re.match(r"^\s*[\(\[\*]*([A-J])(?:[\)\]\*\.\:\s]|$)", clean_target, re.IGNORECASE)
    if first_token_match:
        cand = first_token_match.group(1).upper()
        if cand in options:
            return cand

    # 4단계: 전체 텍스트에서 결론 블록 역추적
    diag_block = re.search(
        r"(?:Diagnosis Candidate|Diagnosis Conclusion|Final Choice).*?(?=(?:\n\s*(?:\*\*|##)\s*(?:Rationale|Conclusion|Evidence Analysis|Reasoning Process)|\Z))",
        full_text,
        re.DOTALL | re.IGNORECASE
    )
    if diag_block:
        block_text = diag_block.group(0)
        for line in block_text.splitlines():
            b_opt = find_option_in_text(line, options)
            if b_opt:
                return b_opt
        b_opt = find_option_in_text(block_text, options)
        if b_opt:
            return b_opt

    # 5단계: 보기 본문 단어 오버랩 검사
    target_lower = re.sub(r"[^\w\s]", " ", clean_target.lower())
    target_words = set(target_lower.split())
    best_opt = ""
    best_score = 0.0
    for opt_key, opt_val in options.items():
        val_clean = opt_val.strip().lower()
        val_sub = re.sub(r"[^\w\s]", " ", val_clean)
        val_words = set(val_sub.split())
        if len(val_clean) > 8 and (val_clean in clean_target.lower() or val_clean[:25] in clean_target.lower()):
            return opt_key
        if val_words:
            overlap = len(target_words & val_words) / len(val_words)
            if overlap > best_score and overlap >= 0.7:
                best_score = overlap
                best_opt = opt_key
    if best_opt:
        return best_opt

    # 6단계: 최종 백업
    all_opt_matches = []
    for opt_key in options.keys():
        patterns = [
            rf"(?:Option\s*Letter|Option|Choice|Answer\s*(?:is|:)?)\s*[:\s]*\(?{opt_key}\)?\b",
            rf"\({opt_key}\)",
            rf"\[{opt_key}\]",
            rf"\*\*{opt_key}\*\*",
            rf"\*\*\({opt_key}\)\*\*",
            rf"\*\*{opt_key}\)",
            rf"\*\*{opt_key}\.\*?",
            rf"(?:^|[\s\*_#:])\(?{opt_key}\)?[\.\:\)](?:\s|\*|$)",
        ]
        for pat in patterns:
            for m in re.finditer(pat, full_text, re.IGNORECASE):
                all_opt_matches.append((m.start(), opt_key))
    if all_opt_matches:
        all_opt_matches.sort(key=lambda x: x[0])
        return all_opt_matches[-1][1]

    return ""


def parse_medgemma_output(raw_output: str, options: Dict[str, str]) -> str:
    """MedGemma 응답의 박스 표기와 최종 답변 부분에서 선택지를 추출한다."""
    if not raw_output:
        return "A"

    final_section = raw_output
    if "<unused95>" in raw_output:
        parts = raw_output.split("<unused95>")
        if len(parts[-1].strip()) > 2:
            final_section = parts[-1]

    # 1. \boxed{X} 탐색
    for text_to_search in [final_section, raw_output]:
        boxed = re.findall(r"\\boxed\{\s*\(?([A-J])\)?\s*\}", text_to_search)
        if boxed:
            return boxed[-1].upper()

    # 2. Final Answer 변형 탐색
    fa_patterns = [
        r"Final\s*Answer[^\n]*?[:\s\*_]+([A-J])\b",
        r"Final\s*Answer[^\n]*?Option\s*[:\s\*_]*\(?([A-J])\)?",
        r"Final\s*Answer[^\n]*?(?:is|=)\s*[:\s\*_]*\(?([A-J])\)?",
        r"The\s*correct\s*option\s*is\s*\(?([A-J])\)?",
        r"correct\s*answer\s*is\s*\(?([A-J])\)?"
    ]
    for text_to_search in [final_section, raw_output]:
        for pat in fa_patterns:
            m = re.findall(pat, text_to_search, re.IGNORECASE)
            if m:
                cand = m[-1].upper()
                if cand in options:
                    return cand

    # 3. 마지막 줄 역추적
    for line in reversed(raw_output.strip().split("\n")):
        line_str = line.strip()
        if not line_str:
            continue
        opt = find_option_in_text(line_str, options)
        if opt:
            return opt

    fallback = extract_option_choice("", raw_output, options)
    return fallback if fallback in options else "A"


def parse_qwen3_camec_output(raw_output: str, options: Dict[str, str]) -> str:
    """Qwen 응답에서 Diagnosis Candidate 항목을 우선 확인한다."""
    if not raw_output:
        return "A"

    diag_match = re.search(r"(?:\*\*|##)?\s*Diagnosis Candidate\s*(?:\*\*|##)?[:\s]*(.*)", raw_output, re.DOTALL | re.IGNORECASE)
    diagnosis_candidate = ""
    if diag_match:
        raw_diag = diag_match.group(1).strip()
        selected_line = ""
        for l in raw_diag.split("\n"):
            l_str = l.strip()
            if not l_str:
                continue
            opt_found = find_option_in_text(l_str, options)
            if opt_found:
                selected_line = l_str
                break
        diagnosis_candidate = selected_line if selected_line else raw_diag

    if not diagnosis_candidate:
        diagnosis_candidate = raw_output.strip().split("\n")[-1]

    pred = extract_option_choice(diagnosis_candidate, raw_output, options)
    return pred if pred in options else "A"


def build_medgemma_prompt(question_text: str, options: Dict[str, str]) -> str:
    """MedGemma 1.5 4B 구글 공식 CoT 프롬프트 (단일 User턴)"""
    opts_str = "\n".join([f"({k}) {v}" for k, v in sorted(options.items())])
    return (
        f"Question: {question_text.strip()}\n\n"
        f"Options:\n{opts_str}\n\n"
        "Please reason through the question step by step and then provide the final answer choice."
    )


def build_qwen_camec_prompt(question_text: str, options: Dict[str, str]) -> str:
    """시스템 1의 내부 추론 역할과 같은 형식으로 Qwen에 질문한다."""
    opts_str = "\n".join([f"({k}) {v}" for k, v in sorted(options.items())])
    opt_guide = ", ".join(sorted(options.keys())) if options else "A, B, C, or D"
    return (
        "You are a medical reasoning expert. Your task is to construct a clear and step-by-step reasoning "
        "process based solely on the clinical information provided in the question (e.g., symptoms, signs, "
        "disease course, and examination results), and propose a diagnosis candidate supported by the given information.\n\n"
        "Please note:\n"
        "- The reasoning must strictly rely on the information explicitly stated in the question;\n"
        "- Do not introduce external or unstated medical facts;\n"
        "- The reasoning process should be logically consistent and well-structured.\n\n"
        f"Input:\nQuestion: {question_text.strip()}\n\nOptions:\n{opts_str}\n\n"
        "Output Format:\n"
        "Reasoning Process:\n"
        "1. <Analyze key clinical information in the question>\n"
        "2. <Explain the clinical implications of each piece of information>\n"
        "3. <Describe the logical relationships among different clues>\n"
        "4. <Rule out inconsistent or unsupported possibilities>\n\n"
        f"Diagnosis Candidate: (<Option Letter: {opt_guide}>) <Diagnosis or action>"
    )


def parse_dispute_queries(raw_output: str, fallback_q: str) -> List[str]:
    """Stage 2 갈등 감별 쿼리 [Query 1], [Query 2] 추출"""
    queries: List[str] = []
    q_section_m = re.search(r"\[?Query\s*1\]?([\s\S]*)", raw_output, re.IGNORECASE)
    search_text = q_section_m.group(0) if q_section_m else raw_output

    for q_idx in range(1, 3):
        next_q = q_idx + 1
        pattern = rf"\[?Query\s*{q_idx}\]?(?:[^\n\r]*\n)?([\s\S]*?)(?=\[?Query\s*{next_q}\]|\Z)"
        m = re.search(pattern, search_text, re.IGNORECASE)
        if m:
            chunk = m.group(1).strip()
            lines = [l.strip().strip("\"'[]*") for l in chunk.split("\n") if l.strip()]
            for l in lines:
                if re.match(r"^\(?(?:BM25|retriever)\b", l, re.IGNORECASE) or l.lower() == "xxx":
                    continue
                if len(l) > 3:
                    queries.append(l)
                    break
        if len(queries) < q_idx:
            pattern_fallback = rf"\[?Query\s*{q_idx}\]?[:\s\-]+([^\n\r]+)"
            q_m = re.search(pattern_fallback, search_text, re.IGNORECASE)
            if q_m:
                clean_q = q_m.group(1).strip().strip("\"'<>[]*")
                if clean_q.lower() != "xxx" and len(clean_q) > 3:
                    queries.append(clean_q)

    if not queries:
        queries = [fallback_q]
    return queries[:2]


# ==============================================================================
# 4. Stage 3 D2-RAG 대조 해독 로직
# ==============================================================================
def build_d2_main_messages(stem: str, options: Optional[Dict[str, str]] = None) -> List[Dict[str, str]]:
    opt_guide = ", ".join(sorted(options.keys())) if options else "A, B, C, D, or E"
    content = (
        "You are a helpful medical assistant. Answer the upcoming multiple-choice question "
        f"with only the final option letter (e.g., {opt_guide}) without explanations.\n\n{stem}"
    )
    return [{"role": "user", "content": content}]


def build_d2_ctx_messages(stem: str, docs: List[RetrievedDocument], options: Optional[Dict[str, str]] = None) -> List[Dict[str, str]]:
    opt_guide = ", ".join(sorted(options.keys())) if options else "A, B, C, D, or E"
    if not docs:
        body = "No retrieved documents were provided."
    else:
        chunks = []
        for i, d in enumerate(docs):
            title = getattr(d, "title", None) or f"doc_{i+1}"
            content = getattr(d, "content", "").strip()
            chunks.append(f"[{i+1}] Title: {title}\n{content}")
        body = EVIDENCE_SEP.join(chunks)

    content = (
        "You are a helpful medical assistant. The following retrieved documents are provided verbatim before the question:\n\n"
        f"{body}\n\n"
        "Answer the upcoming multiple-choice question with only the final option letter "
        f"(e.g., {opt_guide}) without explanations.\n\n{stem}"
    )
    return [{"role": "user", "content": content}]


def run_d2_contrastive_decoding(
    query: MedicalQuery,
    supp_docs: List[RetrievedDocument],
    qwen_client: RobustVLLMClient
) -> Tuple[str, str, float]:
    """Qwen3-4B로 D2-RAG (PPL delta 계산 및 ACD 대조 해독) 실행"""
    stem = build_stem(query)
    base_messages = build_d2_main_messages(stem, query.options)
    ctx_messages = build_d2_ctx_messages(stem, supp_docs, query.options)

    base_out = qwen_client.generate_with_logprobs(base_messages, top_logprobs=5)
    ctx_out = qwen_client.generate_with_logprobs(ctx_messages, top_logprobs=5)

    raw_base = base_out.get("response", "").strip()
    raw_ctx = ctx_out.get("response", "").strip()
    base_lps = base_out.get("logprobs", [])
    ctx_lps = ctx_out.get("logprobs", [])

    ppl_base = compute_ppl_from_logprobs(base_lps)
    ppl_ctx = compute_ppl_from_logprobs(ctx_lps)
    delta = (ppl_base - ppl_ctx) / ppl_base if ppl_base > 0 else 0.0

    if delta < HARMFUL_THRESHOLD:
        strategy = "ctx-neg-acd"
    elif delta > USEFUL_THRESHOLD:
        strategy = "ctx-pos-acd"
    else:
        strategy = "ctx-normal"

    choice_base = find_option_in_text(raw_base, query.options) or "A"
    choice_ctx = find_option_in_text(raw_ctx, query.options) or "A"

    final_choice = apply_contrastive_decoding(
        strategy=strategy,
        choice_base=choice_base,
        choice_ctx=choice_ctx,
        base_lps=base_lps,
        ctx_lps=ctx_lps,
        options=query.options,
        alpha_pos=1.0,
        alpha_neg=0.1
    )
    return final_choice, strategy, delta


# ==============================================================================
# 5. 평가 데이터의 정답 기호 변환 및 문항 처리
# ==============================================================================
def ground_truth_choice(item: Dict[str, Any], options: Dict[str, str]) -> str:
    """Read the recorded answer key without confusing MedQA answer text with a letter."""
    keys = sorted(options)
    if item.get("answer_idx") is not None:
        value = item["answer_idx"]
    elif item.get("cop") is not None:
        # The MedMCQA input used by both thesis pipelines numbers its options 1–4.
        try:
            number = int(item["cop"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid MedMCQA cop for {item.get('id')!r}") from exc
        if not 1 <= number <= 4 or "ABCD"[number - 1] not in options:
            raise ValueError(f"Expected a one-based MedMCQA cop (1–4) for {item.get('id')!r}")
        return "ABCD"[number - 1]
    else:
        value = item.get("answer")
        if value is None or value == "":
            value = item.get("ground_truth")

    if isinstance(value, int) and 0 <= value < len(keys):
        return keys[value]
    if isinstance(value, str):
        label = value.strip().upper()
        if label in options:
            return label
    raise ValueError(f"Expected an answer key in {keys} for {item.get('id')!r}")


def benchmark_options(item: Dict[str, Any]) -> Dict[str, str]:
    if isinstance(item.get("options"), dict) and item["options"]:
        return item["options"]
    options = {}
    for letter in "ABCD":
        value = item.get("op" + letter.lower())
        if value is None:
            value = item.get(letter)
        if value is not None:
            options[letter] = str(value).strip()
    return options


def process_single_case(
    item: Dict[str, Any],
    med_client: RobustVLLMClient,
    qwen_client: RobustVLLMClient,
    retriever: MedRAGRetriever
) -> Dict[str, Any]:
    qid = item.get("id")
    q_text = item.get("question", "")

    options = benchmark_options(item)
    gt = ground_truth_choice(item, options)

    subset = item.get("subset") or item.get("subject_name") or ""

    query = MedicalQuery(id=qid, question=q_text, options=options, ground_truth=gt)
    t0 = time.time()

    # -------------------------------------------------------------------------
    # [Stage 1] 두 모델이 서로의 응답을 보지 않고 초기 답변을 생성한다.
    # -------------------------------------------------------------------------
    p_med = build_medgemma_prompt(q_text, options)
    p_qwen = build_qwen_camec_prompt(q_text, options)

    raw_med = med_client.generate(p_med)
    med_choice = parse_medgemma_output(raw_med, options)

    raw_qwen = qwen_client.generate(p_qwen)
    qwen_choice = parse_qwen3_camec_output(raw_qwen, options)

    # -------------------------------------------------------------------------
    # [Gating & Decision] 일치 여부에 따른 분기
    # -------------------------------------------------------------------------
    if med_choice == qwen_choice:
        # [Case 1: 합의군] 검색 없이 조기 확정 (Early Exit)
        final_choice = med_choice
        case_type = "agreement_early_exit"
        strategy = "none_early_exit"
        delta = 0.0
        queries_k2 = []
        num_docs = 0
    else:
        # [Case 2: 갈등군] Stage 2 갈등 쿼리 생성 -> 검색 -> Stage 3 D2-RAG
        case_type = "conflict_d2_resolved"

        opts_str = "\n".join([f"({k}) {v}" for k, v in sorted(options.items())])
        ans_1 = f"Candidate Choice: ({med_choice})\nReasoning Summary:\n{raw_med[:800]}".strip()
        ans_2 = f"Candidate Choice: ({qwen_choice})\nReasoning Summary:\n{raw_qwen[:800]}".strip()

        dispute_prompt = STAGE2_RETRIEVAL_AGENT_DISPUTE_PROMPT.format(
            cot_choice=med_choice,
            rag_choice=qwen_choice,
            question=q_text,
            options=opts_str,
            answers_1=ans_1,
            answers_2=ans_2
        )
        raw_dispute = qwen_client.generate(dispute_prompt).strip()
        fallback_q = f"{q_text} {med_choice} {qwen_choice}"
        queries_k2 = parse_dispute_queries(raw_dispute, fallback_q=fallback_q)

        # 질의별 상위 두 문헌을 모아 중복을 제거한다.
        all_docs: List[RetrievedDocument] = []
        for q in queries_k2:
            try:
                docs = retriever.retrieve_and_rerank(query=q, top_k=2)
                all_docs.extend(docs)
            except Exception as exc:
                warn(f"Retrieval failed for question {qid!r}: {exc}", RuntimeWarning)
        seen_ids = set()
        supp_docs = []
        for d in all_docs:
            if d.doc_id not in seen_ids:
                seen_ids.add(d.doc_id)
                supp_docs.append(d)
        supp_docs.sort(key=lambda d: getattr(d, "score", 0.0), reverse=True)
        supp_docs = supp_docs[:4]
        num_docs = len(supp_docs)

        # D2-RAG 대조 해독 결정
        d2_choice, strategy, delta = run_d2_contrastive_decoding(query, supp_docs, qwen_client)
        final_choice = d2_choice

    latency = time.time() - t0
    is_correct = (final_choice.upper() == gt.upper()) if (final_choice and gt) else False

    return {
        "query_id": qid,
        "subset": subset,
        "question": q_text,
        "options": options,
        "ground_truth": gt,
        "med_choice": med_choice,
        "qwen_choice": qwen_choice,
        "final_choice": final_choice,
        "is_correct": is_correct,
        "case_type": case_type,
        "strategy": strategy,
        "delta": round(delta, 4),
        "queries_k2": queries_k2,
        "num_docs": num_docs,
        "latency": round(latency, 2),
        "raw_med": raw_med,
        "raw_qwen": raw_qwen
    }


# ==============================================================================
# 6. 메인 실행 함수
# ==============================================================================
def load_benchmark_items(path: Path) -> Dict[str, Dict[str, Any]]:
    content = path.read_text(encoding="utf-8").strip()
    if content.startswith("["):
        rows = enumerate(json.loads(content))
    else:
        rows = ((i, json.loads(line)) for i, line in enumerate(content.splitlines()) if line.strip())
    items = {}
    for i, item in rows:
        qid = item.get("id")
        if qid is None or qid == "":
            qid = f"case_{i}"
        if qid in items:
            raise ValueError(f"Duplicate question ID {qid!r} in {path}")
        item["id"] = qid
        ground_truth_choice(item, benchmark_options(item))
        items[qid] = item
    if not items:
        raise ValueError(f"Empty evaluation dataset: {path}")
    return items


def read_previous_results(path: Path, items: dict) -> Dict[str, dict]:
    results = {}
    if not path.exists():
        return results
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} on line {line_no}") from exc
            qid = rec["query_id"]
            if qid in results:
                raise ValueError(f"Duplicate result for {qid!r} in {path}")
            item = items.get(qid)
            if item is None or rec.get("question") != item["question"]:
                raise ValueError(f"Result for {qid!r} is from a different dataset: {path}")
            options = benchmark_options(item)
            gold = ground_truth_choice(item, options)
            if rec.get("options") != options or rec.get("ground_truth") != gold:
                raise ValueError(f"Options or answer key differ for {qid!r}; use a new output file")
            results[qid] = rec
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate the MedGemma-4B and Qwen3-4B medical QA system.")
    parser.add_argument("--data_path", default="data/medqa_test.json", help="Benchmark in the project JSONL or JSON format")
    parser.add_argument("--output_file", default="result/results_medqa_4b_dual_full_pipeline.jsonl")
    parser.add_argument("--log_file", default="result/eval_4b_dual_full_pipeline.log")
    parser.add_argument("--med_host", default="http://localhost:8000")
    parser.add_argument("--qwen_host", default="http://localhost:8001")
    parser.add_argument("--med_model", default="google/medgemma-1.5-4b-it")
    parser.add_argument("--qwen_model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate the first N questions")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive integers")

    data_path = Path(args.data_path)
    output_path = Path(args.output_file)
    if len({p.resolve() for p in (data_path, output_path, Path(args.log_file))}) != 3:
        parser.error("input, output and log must be different files")
    items = load_benchmark_items(data_path)
    dataset = list(items.values())[:args.limit]
    total = len(dataset)
    previous = read_previous_results(output_path, items)
    selected = [previous[item["id"]] for item in dataset if item["id"] in previous]
    todo = [item for item in dataset if item["id"] not in previous]
    completed = len(selected)
    correct = sum(bool(r["is_correct"]) for r in selected)
    med_correct = sum(r["med_choice"] == r["ground_truth"] for r in selected)
    qwen_correct = sum(r["qwen_choice"] == r["ground_truth"] for r in selected)
    skipped_search = sum(r["case_type"] == "agreement_early_exit" for r in selected)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger = EvalLogger(args.log_file)
    logger.log(f"MedGemma: {args.med_model} @ {args.med_host}")
    logger.log(f"Qwen: {args.qwen_model} @ {args.qwen_host}")
    logger.log(f"문항 {total}개 | 기존 결과 {completed}개 | 병렬 문항 수 {args.workers}")
    logger.log(f"문항별 결과: {output_path} | 실행 기록: {args.log_file}")

    if todo:
        med_client = RobustVLLMClient(args.med_model, args.med_host, temperature=0.0, max_tokens=2048)
        qwen_client = RobustVLLMClient(
            args.qwen_model, args.qwen_host, temperature=0.0, max_tokens=2048,
            chat_template_kwargs={"enable_thinking": False},
        )
        retriever = MedRAGRetriever()
        failures = 0
        if output_path.exists() and output_path.stat().st_size:
            # Valid JSONL exports can end immediately after the final record.
            with output_path.open("rb+") as f:
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    f.write(b"\n")
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(process_single_case, item, med_client, qwen_client, retriever): item["id"]
                for item in todo
            }
            for future in as_completed(futures):
                qid = futures[future]
                try:
                    rec = future.result()
                except Exception as exc:
                    failures += 1
                    logger.log(f"ID: {qid} | 처리 실패: {exc}")
                    continue
                with output_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed += 1
                correct += int(rec["is_correct"])
                med_correct += int(rec["med_choice"] == rec["ground_truth"])
                qwen_correct += int(rec["qwen_choice"] == rec["ground_truth"])
                skipped_search += int(rec["case_type"] == "agreement_early_exit")
                logger.log(
                    f"[{completed}/{total}] ID: {qid} | GT: {rec['ground_truth']} | "
                    f"Med: {rec['med_choice']} | Qwen: {rec['qwen_choice']} | 최종: {rec['final_choice']} | "
                    f"{rec['case_type']} | 전략: {rec['strategy']} | δ={rec['delta']} | {rec['latency']}s | "
                    f"누적 정답 수(전체 {total}문항): Med {med_correct}, Qwen {qwen_correct}, 최종 {correct}"
                )
        if failures:
            raise SystemExit(f"{failures} questions failed; completed questions are saved in {output_path}")
    logger.log(f"검색 생략: {skipped_search} / {total}")
    for label, count in (("MedGemma 초기", med_correct), ("Qwen 초기", qwen_correct), ("최종", correct)):
        logger.log(f"{label} 정확도: {count / total * 100:.2f}% ({count:,} / {total:,})")


if __name__ == "__main__":
    main()

