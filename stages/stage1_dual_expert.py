"""
Stage 1: 내부 추론과 일차 검색 기반 응답 생성 (Dual-Expert Generation)
CAMEC 논문 Table 12의 프롬프트 템플릿(English Version)을 기반으로 한 E_CoT 및 E_RAG 추론 구현
"""
import os
import re
import threading
from typing import Optional, Any, List, Dict
from schema import MedicalQuery, CoTReport, RAGReport, Stage1Output, RetrievedDocument
from config import RAGConfig, default_config
from retriever import MedRAGRetriever
from stages.entropy_utils import compute_q_int


# ==========================================
# CAMEC Table 12를 참고한 프롬프트
# ==========================================

COT_EXPERT_PROMPT_TEMPLATE = """You are a medical reasoning expert. Your task is to construct a clear and step-by-step reasoning process based solely on the clinical information provided in the question (e.g., symptoms, signs, disease course, and examination results), and propose a diagnosis candidate supported by the given information.

Please note:
- The reasoning must strictly rely on the information explicitly stated in the question;
- Do not introduce external or unstated medical facts;
- The reasoning process should be logically consistent and well-structured.

Input:
Question: {question_text}

Output Format:
Reasoning Process:
1. <Analyze key clinical information in the question>
2. <Explain the clinical implications of each piece of information>
3. <Describe the logical relationships among different clues>
4. <Rule out inconsistent or unsupported possibilities>

Diagnosis Candidate: (<Option Letter: A, B, C, or D>) <Diagnosis or action>"""

RAG_EXPERT_PROMPT_TEMPLATE = """You are an evidence-based medical analysis expert. Your task is to provide a diagnosis grounded in both the patient's specific presentation and the retrieved medical evidence.

Please note:
- Prioritize specific clinical findings (e.g., calcified mass, abnormal progression, red-flag symptoms) over generic textbook descriptions of common conditions;
- Systematically evaluate the differential options: assess which options are ruled out and which is definitively supported by the patient's findings and references;
- Clearly cite evidence sources to ensure traceability;
- Maintain logical consistency in clinical reasoning.

Input:
Patient Question: {question_text}
Retrieved Evidence: {context}

Output Format:
Evidence Analysis:
- Option Analysis: <Systematically evaluate why each option is supported or ruled out based on evidence & patient findings>
- Synthesis: <Synthesize the key evidence directly pointing to the single best option>
Diagnosis Conclusion: (<Option Letter: A, B, C, or D>) <Diagnosis or action supported by evidence>"""

STAGE1_QUERY_GEN_PROMPT = """Role & Goal:
You are an expert medical librarian and clinical information retrieval specialist.
Your task is to analyze the patient clinical case and generate a focused, keyword-rich search query (8-15 medical keywords) optimized for BM25 retrieval.

Guidelines:
1. Extract objective clinical findings, abnormal lab values, key signs/symptoms, and setting/temporal context from the patient case.
2. Combine with what the question is asking for (e.g., contraindication, first-line treatment, causal organism, mechanism of action, diagnostic test).
3. Exclude generic stop words (e.g., 'patient', 'year-old', 'male', 'female', 'history', 'most', 'likely', 'normal').
4. Output ONLY the search keywords on a single line without any explanations or prefixes.

Patient Clinical Case:
{case_text}

Search Keywords:"""


def parse_q1_query(raw_output: str, fallback_query: str) -> str:
    """Q1 출력에서 깨끗한 단일 키워드 쿼리 추출"""
    lines = [l.strip().strip("\"'[]*# -") for l in raw_output.splitlines() if l.strip()]
    cleaned = ""
    for l in lines:
        if not l.lower().startswith(("role", "goal", "guideline", "output", "clinical", "search", "keyword")):
            cleaned = " ".join(l.replace(",", " ").replace(":", " ").split())
            break
    if not cleaned and lines:
        cleaned = " ".join(lines[0].replace(",", " ").replace(":", " ").split())
    cleaned = re.sub(r"^\[?(?:Q|Query)\s*1?\]?[:\s\-]*", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned if len(cleaned) > 3 else fallback_query


def parse_multi_queries(raw_output: str, fallback_query: str) -> List[str]:
    """[Q1]과 [Q2] (또는 [Query 1], [Query 2])를 정규식으로 안전하게 추출"""
    queries = []
    
    q1_pattern = r"\[?(?:Q|Query)\s*1\]?[:\s\-]*([^\n\r]+(?:\n[^\n\r\[]+)*)"
    q2_pattern = r"\[?(?:Q|Query)\s*2\]?[:\s\-]*([^\n\r]+(?:\n[^\n\r\[]+)*)"

    m1 = re.search(q1_pattern, raw_output, re.IGNORECASE)
    m2 = re.search(q2_pattern, raw_output, re.IGNORECASE)

    for m in (m1, m2):
        if m:
            chunk = m.group(1).strip()
            # 괄호 안의 설명문(예: (Patient Case ONLY), (Options Coverage ONLY)) 제거
            chunk = re.sub(r"^\([^)]+\)\s*[:\-]?\s*", "", chunk).strip()
            clean = " ".join(chunk.replace(",", " ").replace(":", " ").split())
            clean = clean.strip("\"'[]*# -")
            clean = re.sub(r"^\[?(?:Q|Query)\s*[12]\]?[:\s\-]*", "", clean, flags=re.IGNORECASE).strip()
            clean = re.sub(r"^\([^)]+\)\s*[:\-]?\s*", "", clean).strip()
            if len(clean) > 3:
                queries.append(clean)

    if not queries:
        lines = [l.strip().strip("\"'[]*# -") for l in raw_output.splitlines() if l.strip()]
        for l in lines:
            if not l.lower().startswith(("role", "goal", "guideline", "output", "clinical", "patient", "option")):
                queries.append(" ".join(l.replace(",", " ").split()))
            if len(queries) >= 2:
                break

    if not queries:
        queries = [fallback_query, fallback_query]
    elif len(queries) == 1:
        queries.append(queries[0])

    return queries[:2]


def find_option_in_text(text: str, options: Dict[str, str]) -> Optional[str]:
    """한 줄 또는 단락 텍스트에서 명시적 선택지 기호 또는 옵션 텍스트 매칭 (위치 우선순위 기반)"""
    if not text or not options:
        return None
    
    clean_text = text.strip()
    if not clean_text:
        return None

    # 1. 문두/첫 글자가 명확한 선택지로 시작하는 경우 (최우선: 예: "C (진단명)", "(C)", "C.", "**C**", "C")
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
        # 텍스트에서 가장 앞서 등장한 선택지 기호를 채택 (뒤쪽 해설에 낚이지 않음)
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
    """
    단계별로 응답에서 선택지 기호를 추출한다.
    1. 첫 줄 단독 알파벳 또는 문두 선택지 우선 검사
    2. target_text 내 각 줄별 및 전체에서 위치 우선순위 기호 탐색
    3. full_text 결론 블록(Diagnosis Conclusion / Candidate) 탐색
    4. 보기 본문 텍스트 매칭
    """
    if not options:
        return ""

    clean_target = target_text.strip()
    if not clean_target:
        clean_target = full_text.strip()
    if not clean_target:
        return ""

    # 0단계: target_text 첫 줄 자체가 단독 알파벳인 경우 (예: "C", "D", " (A) ", "**B**", "A\n\nExplanation")
    first_line = clean_target.splitlines()[0].strip().strip("()[]*.: \"'").upper()
    if first_line in options:
        return first_line

    # 1단계: target_text를 줄 단위로 검사하여 가장 확실한 선택지 매칭
    for line in clean_target.splitlines():
        line_opt = find_option_in_text(line, options)
        if line_opt:
            return line_opt

    # 2단계: target_text 전체에 대해서도 검사
    whole_opt = find_option_in_text(clean_target, options)
    if whole_opt:
        return whole_opt

    # 3단계: 문두 단독 알파벳 확인 (예: "A. Stable Angina", "A", "(A)")
    first_token_match = re.match(r"^\s*[\(\[\*]*([A-J])(?:[\)\]\*\.\:\s]|$)", clean_target, re.IGNORECASE)
    if first_token_match:
        cand = first_token_match.group(1).upper()
        if cand in options:
            return cand

    # 4단계 (백업): 전체 텍스트에서 결론 블록 역추적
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

    # 5단계: 보기(Options) 본문 텍스트 단어 오버랩 검사
    target_lower = re.sub(r"[^\w\s]", " ", clean_target.lower())
    target_words = set(target_lower.split())

    best_opt = ""
    best_score = 0.0

    for opt_key, opt_val in options.items():
        val_clean = opt_val.strip().lower()
        val_sub = re.sub(r"[^\w\s]", " ", val_clean)
        val_words = set(val_sub.split())

        # (1) 부분 문자열 직접 포함 검사 (가장 확실)
        if len(val_clean) > 8 and (val_clean in clean_target.lower() or val_clean[:25] in clean_target.lower()):
            return opt_key

        # (2) 단어 오버랩(Jaccard / Recall) 기반 검사
        if val_words:
            overlap = len(target_words & val_words) / len(val_words)
            if overlap > best_score and overlap >= 0.7:  # 보기 단어의 70% 이상 포함
                best_score = overlap
                best_opt = opt_key

    if best_opt:
        return best_opt

    # 6단계 (최종 백업): full_text 전체에서 가장 마지막으로 등장하는 선택지 기호 탐색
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


class DualExpertGenerator:
    """CAMEC 기반 이원 전문가 (E_CoT, E_RAG) 생성 관리자"""
    
    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        retriever: Optional[MedRAGRetriever] = None,
        llm_engine: Optional[Any] = None
    ):
        self.config = config or default_config
        self.retriever = retriever
        self.llm_engine = llm_engine

    @staticmethod
    def format_question_with_options(query: MedicalQuery) -> str:
        """질문과 선택지(Options)를 자연스럽게 결합"""
        text = query.question.strip()
        if query.options:
            opts_str = "\n".join([f"({k}) {v}" for k, v in query.options.items()])
            text = f"{text}\n\nOptions:\n{opts_str}"
        return text

    # ----------------------------------------------------
    # 트랙 1: E_CoT (내부 지식 기반 추론)
    # ----------------------------------------------------
    def build_cot_prompt(self, query: MedicalQuery) -> str:
        """CAMEC Table 12 기반 p_CoT 프롬프트 생성"""
        q_formatted = self.format_question_with_options(query)
        return COT_EXPERT_PROMPT_TEMPLATE.format(question_text=q_formatted)

    def parse_cot_response(self, raw_text: str, query: MedicalQuery) -> CoTReport:
        """E_CoT 출력에서 Reasoning Process와 Diagnosis Candidate 추출"""
        reasoning_process = ""
        diagnosis_candidate = ""

        # 마크다운 볼드(**) 및 콜론 유무를 모두 허용하는 정규식
        diag_match = re.search(r"(?:\*\*|##)?\s*Diagnosis Candidate\s*(?:\*\*|##)?[:\s]*(.*)", raw_text, re.DOTALL | re.IGNORECASE)
        reason_match = re.search(r"(?:\*\*|##)?\s*Reasoning Process\s*(?:\*\*|##)?[:\s]*(.*?)(?=(?:\*\*|##)?\s*Diagnosis Candidate|$)", raw_text, re.DOTALL | re.IGNORECASE)

        if diag_match:
            raw_diag = diag_match.group(1).strip()
            selected_line = ""
            for l in raw_diag.split("\n"):
                l_str = l.strip()
                if not l_str:
                    continue
                opt_found = find_option_in_text(l_str, query.options)
                if opt_found:
                    selected_line = l_str
                    break
            diagnosis_candidate = selected_line if selected_line else raw_diag
        if reason_match:
            reasoning_process = reason_match.group(1).strip()

        if not diagnosis_candidate:
            diagnosis_candidate = raw_text.strip().split("\n")[-1]
        if not reasoning_process:
            reasoning_process = raw_text.strip()

        # 3단계 안전 선택지 추출
        final_choice = extract_option_choice(diagnosis_candidate, raw_text, query.options)
        if not final_choice:
            raise ValueError(
                f"[치명적 오류] E_CoT 출력에서 유효한 선택지(A, B, C, D)를 추출하지 못했습니다!\n"
                f"고정값/더미 사용은 엄격히 금지되어 있습니다.\n"
                f"모델 원문 출력:\n{raw_text}"
            )

        return CoTReport(
            expert_type="CoT",
            final_choice=final_choice,
            diagnosis=diagnosis_candidate,
            reasoning_chain=reasoning_process,
            differential_diagnosis="Reasoning step 4에서 도출된 배제 진단",
            confidence=0.0
        )

    def generate_cot(self, query: MedicalQuery, compute_entropy: bool = False) -> CoTReport:
        """E_CoT 실행 (기본: 순수 프롬프트 생성, compute_entropy=True일 때만 logprobs 산출)"""
        prompt = self.build_cot_prompt(query)
        if self.llm_engine is None:
            raise RuntimeError("[치명적 오류] E_CoT 실행을 위한 llm_engine이 주입되지 않았습니다! (고정값/더미 사용 금지)")

        mean_entropy = 0.0
        q_int = 0.0

        if compute_entropy and hasattr(self.llm_engine, "generate_with_logprobs"):
            res = self.llm_engine.generate_with_logprobs(prompt, top_logprobs=5)
            raw_output = res.get("response", "").strip()
            logprobs = res.get("logprobs", [])
            q_int, mean_entropy = compute_q_int(logprobs)
        else:
            raw_output = self.llm_engine.generate(prompt)

        report = self.parse_cot_response(raw_output, query)
        report.entropy = mean_entropy
        report.q_int = q_int
        return report

    # ----------------------------------------------------
    # 트랙 2: E_RAG (1차 검색 기반 근거 추론)
    # ----------------------------------------------------
    def build_rag_prompt(self, query: MedicalQuery, context: str) -> str:
        """CAMEC Table 12 기반 p_RAG 프롬프트 생성"""
        q_formatted = self.format_question_with_options(query)
        return RAG_EXPERT_PROMPT_TEMPLATE.format(question_text=q_formatted, context=context)

    def parse_rag_response(self, raw_text: str, query: MedicalQuery, docs: List[RetrievedDocument]) -> RAGReport:
        """E_RAG 출력에서 Evidence Analysis와 Diagnosis Conclusion 추출"""
        evidence_analysis = ""
        diagnosis_conclusion = ""

        diag_match = re.search(r"(?:\*\*|##)?\s*Diagnosis Conclusion\s*(?:\*\*|##)?[:\s]*(.*)", raw_text, re.DOTALL | re.IGNORECASE)
        evid_match = re.search(r"(?:\*\*|##)?\s*Evidence Analysis\s*(?:\*\*|##)?[:\s]*(.*?)(?=(?:\*\*|##)?\s*Diagnosis Conclusion|$)", raw_text, re.DOTALL | re.IGNORECASE)

        if diag_match:
            raw_diag = diag_match.group(1).strip()
            selected_line = ""
            for l in raw_diag.split("\n"):
                l_str = l.strip()
                if not l_str:
                    continue
                opt_found = find_option_in_text(l_str, query.options)
                if opt_found:
                    selected_line = l_str
                    break
            diagnosis_conclusion = selected_line if selected_line else raw_diag
        if evid_match:
            evidence_analysis = evid_match.group(1).strip()

        if not diagnosis_conclusion:
            diagnosis_conclusion = raw_text.strip().split("\n")[-1]
        if not evidence_analysis:
            evidence_analysis = raw_text.strip()

        # 3단계 안전 선택지 추출
        final_choice = extract_option_choice(diagnosis_conclusion, raw_text, query.options)
        if not final_choice:
            raise ValueError(
                f"[치명적 오류] E_RAG 출력에서 유효한 선택지(A, B, C, D)를 추출하지 못했습니다!\n"
                f"고정값/더미 사용은 엄격히 금지되어 있습니다.\n"
                f"모델 원문 출력:\n{raw_text}"
            )

        # 인용된 근거 리스트 정리
        cited_evidences = []
        for d in docs:
            if d.doc_id in raw_text or d.title in raw_text:
                cited_evidences.append(f"{d.doc_id} ({d.title}): {d.content[:100]}...")

        return RAGReport(
            expert_type="RAG",
            final_choice=final_choice,
            diagnosis=diagnosis_conclusion,
            reasoning_chain=evidence_analysis,
            cited_evidences=cited_evidences,
            retrieved_docs=docs
        )

    def generate_rag(self, query: MedicalQuery, compute_entropy: bool = False) -> RAGReport:
        """E_RAG 실행: 1차 질의 생성 -> BM25 인출 -> MedCPT 리랭킹 -> 추론 (기본: 엔트로피 생략)"""
        if self.retriever is None:
            raise RuntimeError("[치명적 오류] E_RAG 검색을 위한 retriever가 주입되지 않았습니다! (더미 문서 사용 금지)")
        if self.llm_engine is None:
            raise RuntimeError("[치명적 오류] E_RAG 실행을 위한 llm_engine이 주입되지 않았습니다! (고정값/더미 사용 금지)")

        # ── [Step 1] Q1: SLM 기반 환자 임상 소견 & Q2: 선택지 원문 결합 ──
        case_text = query.question.strip()
        prompt_q = STAGE1_QUERY_GEN_PROMPT.format(case_text=case_text)
        raw_q1 = self.llm_engine.generate(prompt_q).strip()
        q1_text = parse_q1_query(raw_q1, fallback_query=case_text)

        # Q2: 모델을 거치지 않고 선택지 원문을 결합한다.
        if query.options:
            q2_text = " ".join(query.options.values()).strip()
        else:
            q2_text = case_text

        queries = [q1_text, q2_text]

        # ── [Step 2] 각 쿼리별로 BM25 후보군 인출 후 합집합 (중복 제거) ──
        all_candidates: List[RetrievedDocument] = []
        seen_ids = set()
        for q_text in queries:
            cands = self.retriever.search_bm25(
                query=q_text,
                k_per_corpus=self.config.bm25_candidate_k_per_corpus,
                corpus="medical"
            )
            for c in cands:
                if c.doc_id not in seen_ids:
                    seen_ids.add(c.doc_id)
                    all_candidates.append(c)

        if not all_candidates:
            all_candidates = self.retriever.search_bm25(
                query=query.question,
                k_per_corpus=self.config.bm25_candidate_k_per_corpus,
                corpus="medical"
            )

        # ── [Step 3] MedCPT Cross-Encoder로 환자 질문 + 4대 선지 전체와 대조하여 Top-4 선별 ──
        rerank_query = self.format_question_with_options(query)
        retrieved_docs = self.retriever.rerank(
            query=rerank_query,
            candidates=all_candidates,
            top_k=self.config.rerank_top_k
        )
        if not retrieved_docs:
            raise RuntimeError("[치명적 오류] E_RAG 1차 검색된 문서가 0건입니다! (더미 문서 사용 금지)")

        # ── [Step 4] 선별된 최정예 Top-4 문서를 CAMEC Table 12 프롬프트에 주입하여 추론 ──
        context = MedRAGRetriever.format_for_prompt(retrieved_docs)
        prompt = self.build_rag_prompt(query, context)

        mean_entropy = 0.0
        q_int = 0.0

        if compute_entropy and hasattr(self.llm_engine, "generate_with_logprobs"):
            res = self.llm_engine.generate_with_logprobs(prompt, top_logprobs=5)
            raw_output = res.get("response", "").strip()
            logprobs = res.get("logprobs", [])
            q_int, mean_entropy = compute_q_int(logprobs)
        else:
            raw_output = self.llm_engine.generate(prompt)

        report = self.parse_rag_response(raw_output, query, retrieved_docs)
        report.entropy = mean_entropy
        report.q_int = q_int
        report.search_query = " | ".join(f"[Q{i+1}] {q}" for i, q in enumerate(queries))
        report.search_queries = queries
        return report

    # ----------------------------------------------------
    # Stage 1 엔트리포인트
    # ----------------------------------------------------
    def run(self, query: MedicalQuery) -> Stage1Output:
        """Stage 1 실행: CoT와 RAG 생성 병렬/순차 수행 후 결합 반환"""
        r_cot = self.generate_cot(query)
        r_rag = self.generate_rag(query)
        return Stage1Output(
            query=query,
            r_cot=r_cot,
            r_rag=r_rag
        )
