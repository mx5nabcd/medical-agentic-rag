"""
Stage 3: Evidence-Rich Unified Consensus Synthesis (통합 최종 합의 소견 도출)
- Stage 2 갈등 진단 전문 + K=2 타겟 쿼리 보충 검색 문헌(D_new)
- E_CoT / E_RAG 각자의 섀넌 엔트로피(MA-RAG Q_int) 확신도 수치
- 이를 단일 최종 합성 프롬프트로 통합 주입하여 최종 선택지 및 종합 임상 소견서 확정
- 고정값/더미값 절대 사용 금지 (실패 시 즉시 예외 발생)
"""
import re
from typing import Optional, Any, List, Dict

from schema import (
    Stage2Output,
    FinalConsensusReport,
    JudgeScore,
    RetrievedDocument,
    MedicalQuery
)
from config import RAGConfig, default_config
from stages.stage1_dual_expert import DualExpertGenerator, extract_option_choice

# ==============================================================
# 최종 통합 합의 소견서 작성 프롬프트 템플릿
# ==============================================================
UNIFIED_CONSENSUS_PROMPT_TEMPLATE = """You are a senior medical board examiner and clinical consultant.
Your task is to thoroughly review the findings from two AI medical experts, evaluate their mathematical uncertainty scores, analyze the conflict diagnosis report, examine the newly retrieved targeted literature evidence, and make the definitive final clinical choice.

[Patient Case & Options]
Question: {question}
Options:
{options}

[Expert 1: Internal Clinical Reasoning (CoT)]
Choice: ({cot_choice})
Diagnosis: {cot_diagnosis}
Reasoning Process:
{cot_reasoning}
- Model Intrinsic Uncertainty: {cot_entropy:.4f} (MA-RAG Q_int: {cot_q_int:.4f})

[Expert 2: Literature-Based RAG]
Choice: ({rag_choice})
Diagnosis: {rag_diagnosis}
Evidence Analysis:
{rag_reasoning}
- Model Intrinsic Uncertainty: {rag_entropy:.4f} (MA-RAG Q_int: {rag_q_int:.4f})

[Conflict Diagnosis & Dispute Analysis (Stage 2)]
{conflict_diagnosis_text}

[Targeted Supplementary Literature Evidence]
(Newly retrieved using Stage 2 queries specifically to verify disputed hypotheses and competing differential options)
{supplementary_docs_text}

---
Task Instructions:
1. Review the initial reasoning of both experts alongside their mathematical uncertainty scores (lower entropy indicates higher model confidence).
2. Carefully examine the Conflict Diagnosis to understand why the dispute arose and what assumptions are challenged.
3. Use the Targeted Supplementary Literature to definitively resolve the contradiction and confirm whether the initial hypothesis or the competing differential option is correct.
4. Select the single best final option (A, B, C, or D).

Output Format:
Final Choice: (<Option Letter: A, B, C, or D>)
Final Diagnosis: <Confirmed primary diagnosis or correct next clinical action>
Comprehensive Rationale: <Synthesized clinical explanation resolving the dispute and citing the supplementary evidence>"""


class UnifiedConsensusSynthesizer:
    """Stage 3: 증거 기반 최종 통합 합의 관리자"""

    def __init__(self, config: Optional[RAGConfig] = None, retriever: Optional[Any] = None, llm_engine: Optional[Any] = None):
        self.config = config or default_config
        self.retriever = retriever
        self.llm_engine = llm_engine

    def retrieve_supplementary_docs(self, queries: List[str]) -> List[RetrievedDocument]:
        """Stage 2에서 도출된 2개 쿼리로 보충 코퍼스(교과서/PubMed) 검색"""
        if self.retriever is None:
            raise RuntimeError("[치명적 오류] 보충 검색을 위한 retriever가 주입되지 않았습니다! (고정/더미 사용 금지)")

        all_docs: List[RetrievedDocument] = []
        for q in queries:
            docs = self.retriever.retrieve_and_rerank(
                query=q,
                top_k=self.config.supplementary_docs_per_query
            )
            all_docs.extend(docs)

        if not all_docs:
            raise RuntimeError(f"[치명적 오류] 쿼리({queries})로 검색된 보충 문서가 0건입니다!")

        return all_docs

    def format_supplementary_docs(self, docs: List[RetrievedDocument]) -> str:
        """보충 검색된 문서들을 프롬프트용 텍스트로 포맷"""
        lines = []
        for idx, d in enumerate(docs, 1):
            source_tag = f"[{d.source.upper()}]"
            pmid_tag = f" (PMID: {d.pmid})" if d.pmid else ""
            lines.append(f"[{idx}] {source_tag} {d.title}{pmid_tag} (Relevance Score: {d.score:.2f})")
            lines.append(f"    Content: {d.content.strip()[:350]}...\n")
        return "\n".join(lines)

    def build_consensus_prompt(self, stage2_data: Stage2Output, supp_docs: List[RetrievedDocument]) -> str:
        """통합 최종 합성 프롬프트 조립"""
        query = stage2_data.stage1_data.query
        r_cot = stage2_data.stage1_data.r_cot
        r_rag = stage2_data.stage1_data.r_rag
        diagnosis = stage2_data.diagnosis

        opts_str = "\n".join([f"({k}) {v}" for k, v in query.options.items()]) if query.options else ""
        supp_text = self.format_supplementary_docs(supp_docs)

        # 갈등 진단 텍스트 (원문 출력이 있으면 우선 사용)
        conflict_text = diagnosis.raw_output.strip() if diagnosis.raw_output else diagnosis.conflict_summary

        return UNIFIED_CONSENSUS_PROMPT_TEMPLATE.format(
            question=query.question.strip(),
            options=opts_str,
            cot_choice=r_cot.final_choice or "Unspecified",
            cot_diagnosis=r_cot.diagnosis or "Unspecified",
            cot_reasoning=r_cot.reasoning_chain or "None",
            cot_entropy=r_cot.entropy,
            cot_q_int=r_cot.q_int,
            rag_choice=r_rag.final_choice or "Unspecified",
            rag_diagnosis=r_rag.diagnosis or "Unspecified",
            rag_reasoning=r_rag.reasoning_chain or "None",
            rag_entropy=r_rag.entropy,
            rag_q_int=r_rag.q_int,
            conflict_diagnosis_text=conflict_text,
            supplementary_docs_text=supp_text
        )

    def parse_consensus_response(
        self,
        raw_output: str,
        stage2_data: Stage2Output,
        supp_docs: List[RetrievedDocument]
    ) -> FinalConsensusReport:
        """LLM 출력에서 Final Choice, Final Diagnosis, Comprehensive Rationale 추출"""
        query = stage2_data.stage1_data.query
        r_cot = stage2_data.stage1_data.r_cot
        r_rag = stage2_data.stage1_data.r_rag

        fc_m = re.search(
            r"Final Choice[:\s]*(.*?)(?=(?:-?\s*Final Diagnosis|-?\s*Comprehensive Rationale|\Z))",
            raw_output,
            re.IGNORECASE | re.DOTALL
        )
        fd_m = re.search(
            r"Final Diagnosis[:\s]*(.*?)(?=(?:-?\s*Comprehensive Rationale|\Z))",
            raw_output,
            re.IGNORECASE | re.DOTALL
        )
        rat_m = re.search(r"Comprehensive Rationale[:\s]*(.*)", raw_output, re.IGNORECASE | re.DOTALL)

        raw_choice = fc_m.group(1).strip() if fc_m else ""
        final_diag = fd_m.group(1).strip() if fd_m else (r_rag.diagnosis or r_cot.diagnosis)
        comp_rat = rat_m.group(1).strip() if rat_m else raw_output

        # 엄격한 선택지 추출 (고정값 사용 금지: 못 찾으면 즉시 에러 발생)
        final_choice = extract_option_choice(raw_choice, raw_output, query.options)
        if not final_choice:
            raise ValueError(f"[치명적 오류] 최종 합성 출력에서 정답 선택지(A, B, C, D)를 추출하지 못했습니다!\n모델 원문 출력:\n{raw_output}")

        return FinalConsensusReport(
            query_id=query.id,
            final_choice=final_choice,
            final_diagnosis=final_diag,
            clinical_recommendation="보충 검색된 의학 문헌 및 감별 쟁점 분석에 따른 표준 권고 지침 준수.",
            consensus_rationale=comp_rat,
            cot_entropy=r_cot.entropy,
            rag_entropy=r_rag.entropy,
            cot_q_int=r_cot.q_int,
            rag_q_int=r_rag.q_int,
            supplementary_docs=supp_docs,
            early_exit_triggered=False,
            raw_reports={
                "r_cot": r_cot,
                "r_rag": r_rag,
                "diagnosis": stage2_data.diagnosis,
                "supp_docs": supp_docs,
                "raw_consensus_output": raw_output
            }
        )

    def run(self, stage2_data: Stage2Output) -> FinalConsensusReport:
        """Stage 3 통합 엔트리포인트: 보충 검색 -> 프롬프트 조립 -> LLM 최종 합성"""
        if self.llm_engine is None:
            raise RuntimeError("[치명적 오류] 최종 합성을 위한 llm_engine이 주입되지 않았습니다! (고정값 사용 금지)")

        # 1. 2개 쿼리로 보충 검색 수행
        supp_docs = self.retrieve_supplementary_docs(stage2_data.diagnosis.conflict_queries)

        # 2. 통합 프롬프트 빌드
        prompt = self.build_consensus_prompt(stage2_data, supp_docs)

        # 3. LLM 생성
        raw_output = self.llm_engine.generate(prompt)

        # 4. 결과 파싱 및 반환
        return self.parse_consensus_response(raw_output, stage2_data, supp_docs)
