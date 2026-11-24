"""
Stage 2: 갈등 진단 및 맞춤형 보충 쿼리 생성 (Conflict Diagnosis & Query Generation)
MA-RAG의 Retrieval Agent를 참고하여 초기 두 응답의 일치 여부에 따라 보충 질의를 생성한다.
"""
import re
from typing import Optional, Any, List

from schema import Stage1Output, Stage2Output, ConflictDiagnosis
from config import RAGConfig, default_config

# ==============================================================
# [경우 1] 두 전문가 선택지 일치 시 (Choice_CoT == Choice_RAG)
# 공통 정답 검증 + 나머지 중 가장 유력한 경쟁 선택지(감별 대안) 검증
# ==============================================================
STAGE2_RETRIEVAL_AGENT_CONSENSUS_PROMPT = """Role & Goal:
You are a medical expert. I will provide multiple answers to the same question, which may be incorrect. Both assistants have agreed on Option ({consensus_choice}). Your task is to verify this consensus choice and investigate the single most plausible competing alternative among the remaining options to avoid confirmation bias.

Processing Steps:
1. Analyze the consensus answer and identify key clinical claims requiring verification.
2. Identify the most plausible competing alternative option among the remaining options ({remaining_options}).
3. Generate 2 concise, keyword-rich search queries (5-10 medical keywords each) optimized for BM25 literature retrieval:
   - Query 1: Specific clinical and pathological keywords verifying Option ({consensus_choice}).
   - Query 2: Specific clinical and pathological keywords supporting the strongest competing alternative option.
(Important: Output ONLY the medical search terms. Do NOT include phrases like 'Clinical evidence verifying' or 'Expert hypothesis'.)

Output format:
[Query 1] <medical keywords>
[Query 2] <medical keywords>

Below is a multiple-choice question.
Question
{question}
Options
{options}
---
I will provide several assistant's previous answers, which may be incorrect:
1. The previous answer is:
{answers_1}
2. The previous answer is:
{answers_2}
---
Please analyze the consensus and competing options, and generate 2 concise queries for BM25 retrieval."""


# ==============================================================
# [경우 2] 두 전문가 선택지 불일치 시 (Choice_CoT != Choice_RAG)
# 각 전문가가 선택한 가설 1:1 대조 검증
# ==============================================================
STAGE2_RETRIEVAL_AGENT_DISPUTE_PROMPT = """Role & Goal:
You are a medical expert. I will provide multiple different answers to the same question, which may be incorrect. Expert 1 chose Option ({cot_choice}) while Expert 2 chose Option ({rag_choice}). Your task is to identify the core dispute points and extract key concept queries to verify each expert's hypothesis.

Processing Steps:
1. Analyze the differences and contradictions between the two answers.
2. Extract core clinical keywords from these differences for retrieval.
3. Generate 2 concise, keyword-rich search queries (5-10 medical keywords each) optimized for BM25 literature retrieval:
   - Query 1: Specific clinical and pathological keywords for Option ({cot_choice}) mechanism and symptoms.
   - Query 2: Specific clinical and pathological keywords for Option ({rag_choice}) mechanism and symptoms.
(Important: Output ONLY the medical search terms. Do NOT include phrases like 'Clinical evidence verifying' or 'Expert hypothesis'.)

Output format:
[Query 1] <medical keywords>
[Query 2] <medical keywords>

Below is a multiple-choice question.
Question
{question}
Options
{options}
---
I will provide several assistant's previous answers, which may be incorrect:
1. The previous answer is:
{answers_1}
2. The previous answer is:
{answers_2}
---
Please analyze the differences among the answers and generate 2 concise queries for BM25 retrieval."""


class ConflictDiagnoser:
    """Stage 2: MA-RAG 기반 Retrieval Agent (K=2 쿼리 생성기)"""

    def __init__(self, config: Optional[RAGConfig] = None, llm_engine: Optional[Any] = None):
        self.config = config or default_config
        self.llm_engine = llm_engine

    def build_prompt(self, stage1_data: Stage1Output) -> str:
        """선택지 일치 여부에 따라 분기하여 프롬프트 조립"""
        query = stage1_data.query
        r_cot = stage1_data.r_cot
        r_rag = stage1_data.r_rag

        opts_str = "\n".join([f"({k}) {v}" for k, v in query.options.items()]) if query.options else ""

        ans_1 = (
            f"Candidate Choice: ({r_cot.final_choice}) {r_cot.diagnosis}\n"
            f"Reasoning Process:\n{r_cot.reasoning_chain}"
        )
        ans_2 = (
            f"Candidate Choice: ({r_rag.final_choice}) {r_rag.diagnosis}\n"
            f"Evidence Analysis:\n{r_rag.reasoning_chain}"
        )

        is_same = (
            bool(r_cot.final_choice) and
            bool(r_rag.final_choice) and
            r_cot.final_choice.strip().upper() == r_rag.final_choice.strip().upper()
        )

        if is_same:
            consensus_choice = r_cot.final_choice.strip().upper()
            remaining_keys = [k for k in query.options.keys() if k.strip().upper() != consensus_choice]
            remaining_str = ", ".join(f"Option ({k})" for k in remaining_keys) if remaining_keys else "other remaining options"
            prompt = STAGE2_RETRIEVAL_AGENT_CONSENSUS_PROMPT.format(
                consensus_choice=consensus_choice,
                remaining_options=remaining_str,
                question=query.question.strip(),
                options=opts_str,
                answers_1=ans_1,
                answers_2=ans_2
            )
        else:
            cot_choice = r_cot.final_choice or "Unspecified"
            rag_choice = r_rag.final_choice or "Unspecified"
            prompt = STAGE2_RETRIEVAL_AGENT_DISPUTE_PROMPT.format(
                cot_choice=cot_choice,
                rag_choice=rag_choice,
                question=query.question.strip(),
                options=opts_str,
                answers_1=ans_1,
                answers_2=ans_2
            )

        # UltraMedical 계열 모델에는 출력 형식을 추가로 지정한다.
        model_name = str(getattr(self.llm_engine, "model_name", "")).lower()
        if "ultramedical" in model_name:
            prompt += "\n\n(Important Instructions: You MUST output exactly two distinct lines. Line 1 starting with [Query 1], Line 2 starting with [Query 2]. Each query must be on a single line with 5-10 comma-separated keywords.)"

        return prompt

    def parse_response(self, raw_output: str, stage1_data: Stage1Output) -> ConflictDiagnosis:
        """논문 공식 출력 형식 [Query 1] xxx, [Query 2] xxx를 안전하게 추출"""
        queries: List[str] = []

        # 1. [Query 1] 이후의 쿼리 영역 분리 (앞선 번호 매겨진 차이점 분석과의 혼동 방지)
        q_section_m = re.search(r"\[?Query\s*1\]?([\s\S]*)", raw_output, re.IGNORECASE)
        search_text = q_section_m.group(0) if q_section_m else raw_output

        for q_idx in range(1, self.config.num_conflict_queries + 1):
            next_q = q_idx + 1
            pattern = rf"\[?Query\s*{q_idx}\]?(?:[^\n\r]*\n)?([\s\S]*?)(?=\[?Query\s*{next_q}\]|\Z)"
            m = re.search(pattern, search_text, re.IGNORECASE)
            if m:
                chunk = m.group(1).strip()
                # (1) 따옴표 안의 쿼리 우선
                q_quote = re.search(r'\"([^\"]+)\"', chunk)
                if q_quote and len(q_quote.group(1).strip()) > 3:
                    queries.append(q_quote.group(1).strip())
                    continue
                # (2) 볼드 안의 쿼리 (**xxx**)
                q_bold = re.search(r'\*\*([^\*]+)\*\*', chunk)
                if q_bold and len(q_bold.group(1).strip()) > 5 and not any(k in q_bold.group(1).lower() for k in ["bm25", "query", "expert"]):
                    queries.append(q_bold.group(1).strip())
                    continue
                # (3) 줄별 텍스트 라인 추출
                lines = [l.strip().strip("\"'[]*") for l in chunk.split("\n") if l.strip()]
                found_line = False
                for l in lines:
                    if re.match(r"^\(?(?:BM25|retriever)\b", l, re.IGNORECASE) or l.lower() == "xxx":
                        continue
                    if len(l) > 3:
                        queries.append(l)
                        found_line = True
                        break
                if found_line:
                    continue

            # (4) 단순 라인 패턴 백업
            pattern_fallback = rf"\[?Query\s*{q_idx}\]?[:\s\-]+([^\n\r]+)"
            q_m = re.search(pattern_fallback, search_text, re.IGNORECASE)
            if q_m:
                clean_q = q_m.group(1).strip().strip("\"'<>[]*")
                if clean_q.lower() != "xxx" and len(clean_q) > 3:
                    queries.append(clean_q)

        # 2. 백업: 대괄호 포맷이 생략되었을 경우 일반 줄바꿈에서 유의미한 줄 추출
        if len(queries) < self.config.num_conflict_queries:
            lines = [line.strip().strip("\"'<>[]-0123456789. ") for line in raw_output.split("\n") if line.strip()]
            for line in lines:
                if len(line) > 8 and not line.lower().startswith("query") and "retriever" not in line.lower() and line.lower() != "xxx" and line not in queries:
                    queries.append(line)
                if len(queries) >= self.config.num_conflict_queries:
                    break

        # 3. 안전 폴백: 만약 1개 쿼리에 키워드가 길게 나열된 경우(쉼표 6개 이상), 절반으로 분할하여 Query 1 & Query 2 생성
        if len(queries) == 1:
            q_single = queries[0]
            parts = [p.strip() for p in re.split(r"[,;\n]+", q_single) if len(p.strip()) > 2]
            if len(parts) >= 6:
                mid = len(parts) // 2
                queries = [", ".join(parts[:mid]), ", ".join(parts[mid:mid*2])]
            else:
                # 짧은 질의 하나만 얻은 경우 질문 원문을 두 번째 질의로 추가한다.
                queries.append(stage1_data.query.question.strip())

        # 4. 아예 쿼리를 추출하지 못한 경우(극단적 예외): 환자 임상 케이스 원문으로 2개 쿼리 보충
        if not queries:
            queries = [
                stage1_data.query.question.strip(),
                f"diagnosis and treatment options for {stage1_data.query.question[:80]}"
            ]

        final_queries = queries[:self.config.num_conflict_queries]

        # [Query 1] 앞부분에 모델이 출력한 차이점/갈등 분석 내용이 있는지 확인
        pre_query_text = ""
        m_split = re.split(r"\[?Query\s*1\]?", raw_output, flags=re.IGNORECASE)
        if len(m_split) > 1 and len(m_split[0].strip()) > 10:
            pre_query_text = m_split[0].strip()

        summary = pre_query_text if pre_query_text else f"E_CoT({stage1_data.r_cot.final_choice})와 E_RAG({stage1_data.r_rag.final_choice})의 답변 차이로부터 도출된 BM25 보충 검색 쿼리."

        return ConflictDiagnosis(
            has_conflict=True,
            conflict_dimension="Medical Dispute & Verification",
            conflict_summary=summary,
            conflict_queries=final_queries,
            early_exit=False,
            raw_output=raw_output
        )

    def diagnose(self, stage1_data: Stage1Output) -> ConflictDiagnosis:
        """Stage 2 실행: 논문 27p 프롬프트 조립 -> LLM 추론 -> 쿼리 반환"""
        prompt = self.build_prompt(stage1_data)
        if self.llm_engine is None:
            raise RuntimeError("[치명적 오류] Stage 2 갈등 진단을 위한 llm_engine이 주입되지 않았습니다! (고정값/더미 사용 금지)")
        raw_output = self.llm_engine.generate(prompt)
        return self.parse_response(raw_output, stage1_data)

    def run(self, stage1_data: Stage1Output) -> Stage2Output:
        """Stage 2 엔트리포인트: 진단 수행 및 Stage2Output 래핑"""
        diagnosis = self.diagnose(stage1_data)
        return Stage2Output(
            stage1_data=stage1_data,
            diagnosis=diagnosis
        )
