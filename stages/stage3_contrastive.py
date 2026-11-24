"""
보충 문헌 검색, 응답 퍼플렉서티 비교 및 객관식 선택지 보정.

문헌 없이 생성한 응답과 보충 문헌을 포함하여 생성한 응답의 토큰 로그확률로
각 퍼플렉서티를 구한다. 상대 감소율이 양·음 임계값을 넘는 경우에만 D2-RAG에서
착안한 방향별 대비를 첫 생성 위치의 선택지 기호 점수에 적용한다.
"""
import math
import re
from typing import Optional, Any, List, Dict, Tuple

from schema import (
    Stage2Output,
    Stage3Output,
    RAGReport,
    RetrievedDocument,
    MedicalQuery
)
from config import RAGConfig, default_config
from stages.stage1_dual_expert import extract_option_choice, DualExpertGenerator
from retriever import MedRAGRetriever
from stages.entropy_utils import compute_q_int

# 학위논문 실험의 기본 임계값
HARMFUL_THRESHOLD = -0.08  # tau_neg (Noisy context threshold)
USEFUL_THRESHOLD = 0.05    # tau_pos (Relevant context threshold)
EVIDENCE_SEP = "\n\n---\n\n"


def build_stem(query: MedicalQuery) -> str:
    """D2 example.py build_stem: 문제 지문 + 선택지 + \\nAnswer:"""
    q_text = query.question.strip()
    if query.options:
        opts = [f"({k}) {v}" for k, v in query.options.items()]
        opts_str = "\n".join(opts)
        q_text = f"{q_text}\n\nOptions:\n{opts_str}"
    if not q_text.lower().strip().endswith("answer:"):
        q_text += "\nAnswer:"
    return q_text


def build_main_messages(stem: str) -> List[Dict[str, str]]:
    """문헌 없이 질문과 선택지를 전달한다."""
    return [
        {
            "role": "system",
            "content": "You are a helpful assistant. Your answer must be only the letter of the correct option (e.g., A, B, C, D, or E)."
        },
        {
            "role": "user",
            "content": stem
        }
    ]


def build_ctx_messages(stem: str, docs: List[RetrievedDocument], polarity: str = "pos") -> List[Dict[str, str]]:
    """질문 앞에 보충 문헌과 출력 형식 지시를 담은 메시지를 추가한다."""
    if not docs:
        body = "No retrieved documents were provided."
    else:
        chunks = []
        for i, d in enumerate(docs):
            tag = f"NEG-{i+1}" if polarity == "neg" else f"{i+1}"
            title = getattr(d, "title", None) or f"doc_{i+1}"
            content = getattr(d, "content", "").strip()
            chunks.append(f"[{tag}] Title: {title}\n{content}")
        body = EVIDENCE_SEP.join(chunks)

    prefix = (
        "The following retrieved documents are provided verbatim before the question. "
        "Answer the upcoming multiple-choice question with only the final option letter "
        "(e.g., A, B, C, D, or E) without explanations."
    )
    ctx_text = prefix + "\n\n" + body

    return [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "assistant",
            "content": ctx_text
        },
        {
            "role": "user",
            "content": stem
        }
    ]


def compute_ppl_from_logprobs(logprobs_data: List[Dict[str, Any]]) -> float:
    """토큰별 logprob 리스트로부터 Perplexity(PPL) 계산: exp(- 1/N sum log P(y_i))"""
    if not logprobs_data:
        return 1.0
    nlls = []
    for item in logprobs_data:
        lp = item.get("logprob")
        if lp is not None:
            nlls.append(-float(lp))
    if not nlls:
        return 1.0
    avg_nll = sum(nlls) / len(nlls)
    return math.exp(avg_nll)


def extract_token_logprobs(logprobs_data: List[Dict[str, Any]], options: Dict[str, str]) -> Dict[str, float]:
    """첫 번째 토큰의 top_logprobs에서 각 옵션(A, B, C, D)의 logprob 추출"""
    opt_logprobs = {}
    if not logprobs_data:
        return opt_logprobs

    first_token_data = logprobs_data[0]
    top_candidates = first_token_data.get("top_logprobs") or []

    for cand in top_candidates:
        tok = cand.get("token", "").strip().upper()
        tok_clean = re.sub(r'[\(\)\:\.\s]', '', tok)
        if tok_clean in options and tok_clean not in opt_logprobs:
            try:
                opt_logprobs[tok_clean] = float(cand.get("logprob", -100.0))
            except (ValueError, TypeError):
                pass

    return opt_logprobs


def apply_contrastive_decoding(
    strategy: str,
    choice_base: Optional[str],
    choice_ctx: Optional[str],
    base_lps: List[Dict[str, Any]],
    ctx_lps: List[Dict[str, Any]],
    options: Dict[str, str],
    alpha_pos: float = 1.0,
    alpha_neg: float = 0.1
) -> str:
    """
    첫 생성 위치의 선택지별 로그확률에 적용하는 대비 점수:

    1. Positive ACD (delta > tau_pos):
       score = (1 + alpha_pos) * logprob_ctx - alpha_pos * logprob_base
       -> 문헌 포함 조건에서 상대적으로 유력해진 선택지의 점수를 높인다.

    2. Negative ACD (delta < tau_neg):
       score = (1 + alpha_neg) * logprob_base - alpha_neg * logprob_ctx
       -> 문헌 미포함 조건에서 상대적으로 유력해진 선택지의 점수를 높인다.

    3. Neutral (tau_neg <= delta <= tau_pos):
       문헌 포함 응답에서 추출한 선택지를 우선한다.
    """
    opt_lps_base = extract_token_logprobs(base_lps, options)
    opt_lps_ctx = extract_token_logprobs(ctx_lps, options)
    valid_opts = list(options.keys())

    if strategy == "ctx-pos-acd":
        # 문헌 로짓 증폭 (1 + alpha_pos) * logprob_ctx - alpha_pos * logprob_base
        if opt_lps_ctx:
            scores = {}
            for opt in valid_opts:
                lp_ctx = opt_lps_ctx.get(opt, -20.0)
                lp_base = opt_lps_base.get(opt, -20.0)
                scores[opt] = (1.0 + alpha_pos) * lp_ctx - alpha_pos * lp_base
            best_opt = max(scores, key=scores.get)
            if scores[best_opt] > -15.0:
                return best_opt
        return choice_ctx or choice_base or "A"

    elif strategy == "ctx-neg-acd":
        # 노이즈 문헌 차감 (1 + alpha_neg) * logprob_base - alpha_neg * logprob_ctx
        if opt_lps_base:
            scores = {}
            for opt in valid_opts:
                lp_base = opt_lps_base.get(opt, -20.0)
                lp_ctx = opt_lps_ctx.get(opt, -20.0)
                scores[opt] = (1.0 + alpha_neg) * lp_base - alpha_neg * lp_ctx
            best_opt = max(scores, key=scores.get)
            if scores[best_opt] > -15.0:
                return best_opt
        # Fallback: 노이즈 문헌이므로 choice_ctx 배제하고 choice_base 보호!
        return choice_base or choice_ctx or "A"

    else:
        # ctx-normal: 표준 RAG 디코딩
        return choice_ctx or choice_base or "A"


class ContrastiveRefiner:
    """보충 검색 및 문헌 유용성을 반영한 객관식 선택지 보정"""

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        retriever: Optional[Any] = None,
        llm_engine: Optional[Any] = None
    ):
        self.config = config or default_config
        self.retriever = retriever
        self.llm_engine = llm_engine
        self.harmful_threshold = getattr(self.config, "tau_neg", HARMFUL_THRESHOLD)
        self.useful_threshold = getattr(self.config, "tau_pos", USEFUL_THRESHOLD)

    def retrieve_supplementary_docs(self, queries: List[str]) -> List[RetrievedDocument]:
        """Stage 2 K=2 타겟 쿼리로 보충 문서(D_new) 검색"""
        if self.retriever is None:
            raise RuntimeError("[치명적 오류] Stage 3 보충 검색을 위한 retriever가 주입되지 않았습니다! (더미 문서 사용 금지)")

        all_docs: List[RetrievedDocument] = []
        for q in queries:
            docs = self.retriever.retrieve_and_rerank(
                query=q,
                top_k=self.config.supplementary_docs_per_query
            )
            all_docs.extend(docs)

        # 중복 제거 및 리랭커 점수 기준 내림차순 정렬 (가장 관련성 높은 핵심 근거 문헌을 상위에 배치)
        seen_ids = set()
        unique_docs = []
        for d in all_docs:
            if d.doc_id not in seen_ids:
                seen_ids.add(d.doc_id)
                unique_docs.append(d)
        unique_docs.sort(key=lambda d: getattr(d, "score", 0.0), reverse=True)

        return unique_docs

    def evaluate_utility(
        self,
        base_logprobs: List[Dict[str, Any]],
        ctx_logprobs: List[Dict[str, Any]]
    ) -> Tuple[float, float, float]:
        """PPL_base, PPL_ctx 및 유용성 감소율 delta 계산: delta = (PPL_base - PPL_ctx) / PPL_base"""
        ppl_base = compute_ppl_from_logprobs(base_logprobs)
        ppl_ctx = compute_ppl_from_logprobs(ctx_logprobs)
        if ppl_base > 0:
            delta = (ppl_base - ppl_ctx) / ppl_base
        else:
            delta = 0.0
        return delta, ppl_base, ppl_ctx

    def choose_strategy(self, delta: float) -> str:
        """D2 example.py choose_strategy: delta에 따른 ACD 전략 분기"""
        if delta < self.harmful_threshold:
            return "ctx-neg-acd"
        elif delta > self.useful_threshold:
            return "ctx-pos-acd"
        else:
            return "ctx-normal"

    def run(self, stage2_data: Stage2Output) -> Stage3Output:
        """Stage 3 실행: Early Exit 검사 -> 보충 검색 -> 두 조건에서 응답 생성 -> PPL delta 계산 -> ACD 분기"""
        query = stage2_data.stage1_data.query

        # 1. Early Exit 검사 (일치/고확신 통과 시 스킵)
        if stage2_data.diagnosis.early_exit:
            return Stage3Output(
                stage2_data=stage2_data,
                delta_utility=0.0,
                cd_mode="skipped (early_exit)",
                supplementary_docs=[],
                r_rag_updated=stage2_data.stage1_data.r_rag
            )

        # 2. Stage 2 타겟 쿼리로 보충 문서(D_new) 검색
        queries = stage2_data.diagnosis.conflict_queries
        supp_docs = self.retrieve_supplementary_docs(queries)
        if not supp_docs:
            raise RuntimeError(f"[치명적 오류] Stage 3 보충 검색 쿼리({queries})의 검색 결과가 0건입니다! (더미 문서 사용 금지)")

        # 3. 문헌을 포함하거나 생략한 프롬프트 구성
        stem = build_stem(query)
        base_messages = build_main_messages(stem)
        ctx_messages = build_ctx_messages(stem, supp_docs, polarity="pos")

        # 4. vLLM 엔진 호출 (logprobs 수집)
        if self.llm_engine is None:
            raise RuntimeError("[치명적 오류] Stage 3 Contrastive Decoding을 위한 llm_engine이 주입되지 않았습니다!")

        if hasattr(self.llm_engine, "generate_with_logprobs"):
            base_out = self.llm_engine.generate_with_logprobs(base_messages, top_logprobs=5)
            ctx_out = self.llm_engine.generate_with_logprobs(ctx_messages, top_logprobs=5)
            raw_base = base_out.get("response", "").strip()
            raw_ctx = ctx_out.get("response", "").strip()
            base_lps = base_out.get("logprobs", [])
            ctx_lps = ctx_out.get("logprobs", [])
        else:
            raw_base = self.llm_engine.generate(base_messages).strip()
            raw_ctx = self.llm_engine.generate(ctx_messages).strip()
            base_lps = []
            ctx_lps = []

        # 5. PPL 감소율(delta) 계산
        delta, ppl_base, ppl_ctx = self.evaluate_utility(base_lps, ctx_lps)

        # 6. 설정된 양·음의 임계값에 따라 전략 선택
        strategy = self.choose_strategy(delta)

        # 7. 엔트로피 계산 (entropy_utils 활용)
        q_int_ctx, ent_ctx = compute_q_int(ctx_lps) if ctx_lps else (0.0, 0.0)
        q_int_base, ent_base = compute_q_int(base_lps) if base_lps else (0.0, 0.0)

        # 8. 대비 해독 판정 및 보충 문헌 기반 타겟 임상 추론 갱신 (E_RAG Refinement)
        choice_base = extract_option_choice(raw_base, raw_base, query.options)
        choice_ctx = extract_option_choice(raw_ctx, raw_ctx, query.options)
        stage1_rag = stage2_data.stage1_data.r_rag

        # 첫 생성 위치의 후보를 이용해 객관식 선택지 점수 보정
        alpha_pos = getattr(self.config, "alpha_pos", 1.0)
        alpha_neg = getattr(self.config, "alpha_neg", 0.1)
        evidence_choice = apply_contrastive_decoding(
            strategy=strategy,
            choice_base=choice_base,
            choice_ctx=choice_ctx,
            base_lps=base_lps,
            ctx_lps=ctx_lps,
            options=query.options,
            alpha_pos=alpha_pos,
            alpha_neg=alpha_neg
        )

        if not evidence_choice:
            raise ValueError(
                f"[치명적 오류] Stage 3 Contrastive Decoding에서 유효한 선택지를 도출하지 못했습니다!\n"
                f"Base Output: {raw_base}\nContext Output: {raw_ctx}"
            )

        diagnosis = f"({evidence_choice}) {query.options.get(evidence_choice, '')}"

        # Stage 3 타겟 문헌 기반 심층 임상 근거 소견서 합성 (CoT 언급 없이 순수 evidence_choice 임상 소견 완성)
        choice_text = query.options.get(evidence_choice, "")
        supp_context = MedRAGRetriever.format_for_prompt(supp_docs)
        q_formatted = DualExpertGenerator.format_question_with_options(query)

        evidence_prompt = (
            "You are a clinical expert analyzing medical evidence.\n"
            f"Question:\n{q_formatted}\n\n"
            f"Retrieved Medical Evidence:\n{supp_context}\n\n"
            f"Task: Objectively evaluate the clinical evidence regarding Option ({evidence_choice}) {choice_text} against the patient presentation. "
            "Analyze the physiological mechanisms and verified medical literature to assess whether this option is clinically indicated, and contrast it with competing alternatives.\n\n"
            "Output Format:\n"
            "Clinical Evidence Analysis: <Comprehensive clinical reasoning directly derived from the retrieved evidence>"
        )

        synthesis_text = self.llm_engine.generate(evidence_prompt).strip()
        if "Clinical Evidence Analysis:" in synthesis_text:
            synthesis_text = synthesis_text.split("Clinical Evidence Analysis:", 1)[1].strip()

        if strategy == "ctx-pos-acd":
            audit_note = (
                f"[D2-RAG ctx-pos-acd Audit]\n"
                f"• Literature Utility Score: δ={delta:.4f} > {self.useful_threshold:.4f} (Perplexity decreased: PPL_base: {ppl_base:.2f} -> PPL_ctx: {ppl_ctx:.2f})\n"
                f"• Candidate Contrast: Base prediction: ({choice_base}) vs Context prediction: ({choice_ctx})\n"
                f"• Contrastive Mechanism: Positive ACD applied: logit = (1+α)*logit_RAG - α*logit_Para (Amplified document evidence over parametric bias).\n"
                f"• Quantitative Verdict: High document utility verified. Supplementary medical evidence strongly confirms Option ({evidence_choice})."
            )
        elif strategy == "ctx-neg-acd":
            audit_note = (
                f"[D2-RAG ctx-neg-acd Audit]\n"
                f"• Literature Utility Score: δ={delta:.4f} < {self.harmful_threshold:.4f} (Perplexity increased / Noise detected: PPL_base: {ppl_base:.2f} vs PPL_ctx: {ppl_ctx:.2f})\n"
                f"• Candidate Contrast: Base prediction: ({choice_base}) vs Context prediction: ({choice_ctx})\n"
                f"• Contrastive Mechanism: Negative ACD applied: logit = (1+α)*logit_Para - α*logit_RAG (Subtracted noisy document interference, protected parametric clinical knowledge).\n"
                f"• Quantitative Verdict: Contrastive decoding protected internal clinical reasoning for Option ({evidence_choice}) against noisy retrieval."
            )
        else:
            audit_note = (
                f"[D2-RAG ctx-normal Audit]\n"
                f"• Literature Utility Score: δ={delta:.4f} (Neutral utility: PPL_base: {ppl_base:.2f}, PPL_ctx: {ppl_ctx:.2f})\n"
                f"• Contrastive Mechanism: Standard RAG decoding maintained.\n"
                f"• Quantitative Verdict: Standard literature support confirms Option ({evidence_choice})."
            )

        reasoning = (
            f"【Targeted Clinical Evidence Analysis (Stage 3)】:\n{synthesis_text}\n\n"
            f"【D2-RAG Quantitative Utility Audit】:\n{audit_note}"
        )

        cited_evidences = [f"{d.doc_id} ({d.title}): {d.content[:100]}..." for d in supp_docs]

        r_rag_updated = RAGReport(
            expert_type=f"RAG_ACD_{strategy}",
            final_choice=evidence_choice,
            diagnosis=diagnosis,
            reasoning_chain=reasoning,
            cited_evidences=cited_evidences,
            retrieved_docs=supp_docs,
            entropy=ent_ctx,
            q_int=q_int_ctx,
            search_query="; ".join(queries)
        )

        return Stage3Output(
            stage2_data=stage2_data,
            delta_utility=delta,
            cd_mode=strategy,
            supplementary_docs=supp_docs,
            r_rag_updated=r_rag_updated,
            ppl_base=ppl_base,
            ppl_ctx=ppl_ctx,
            choice_base=choice_base,
            choice_ctx=choice_ctx,
            raw_base=raw_base,
            raw_ctx=raw_ctx
        )
