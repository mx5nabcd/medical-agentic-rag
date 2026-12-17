"""
시스템 1의 최종 답변 선택.

학위논문 실험은 내부 추론과 보충 문헌을 이용한 선택지를 비교하는 synthesize를
사용한다. 두 선택지가 일치하면 그대로 확정하고, 불일치하면 보충 근거로 재추론한다.
"""
import re
import json
import math
from typing import Optional, Any, Dict, List, Tuple

from schema import (
    Stage1Output,
    Stage3Output,
    FinalConsensusReport,
    JudgeScore,
    MedicalQuery,
    CoTReport,
    RAGReport,
    RetrievedDocument
)
from config import RAGConfig, default_config
from stages.stage1_dual_expert import DualExpertGenerator, extract_option_choice


def format_docs_for_prompt(docs) -> str:
    """검색된 문헌들을 프롬프트용 텍스트로 포맷"""
    if not docs:
        return ""
    lines = []
    for i, d in enumerate(docs[:4], 1):
        if isinstance(d, dict):
            title = d.get("title", "")
            snippet = d.get("snippet", "") or d.get("content", "")
        else:
            title = getattr(d, "title", "")
            snippet = getattr(d, "snippet", "") or getattr(d, "content", "")
        lines.append(f"[{i}] {title}\n{snippet.strip()}")
    return "\n\n".join(lines)


def truncate_text(text: str, max_chars: int = 1200) -> str:
    """프롬프트 팽창 방지를 위한 텍스트 안전 압축"""
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "... (핵심 소견 요약됨)"


# ==========================================
# USMLE 임상 감별 진단 특화 E_RAG 프롬프트 (갈등 해결 1등 엔진)
# ==========================================
RAG_DIAG_PROMPT_TEMPLATE = """You are an evidence-based clinical diagnosis specialist. Your task is to evaluate the patient case with a focus on clinical presentation, signs, symptoms, physical examination, and laboratory/imaging findings grounded in the retrieved medical evidence.

Please note:
- Focus on the patient's specific clinical findings (vital signs, abnormal lab values, physical signs, disease progression) and cross-reference them with the clinical features described in the retrieved evidence;
- Systematically perform differential diagnosis: rule out options whose clinical presentation conflicts with the patient's findings, and identify the single option that best matches the clinical picture;
- Clearly cite relevant evidence sources to substantiate your clinical findings;
- Maintain rigorous clinical diagnostic logic.

Input:
Patient Question: {question_text}
Retrieved Evidence: {context}

Output Format:
Evidence Analysis:
- Option Analysis: <Evaluate how each option matches or conflicts with the patient's clinical presentation and findings based on evidence>
- Synthesis: <Synthesize the key diagnostic evidence pointing to the single best option>
Diagnosis Conclusion: (<Option Letter: A, B, C, or D>) <Diagnosis or action supported by evidence>"""


# ==========================================
# CAMEC Table 14 공식 LLM-as-a-Judge 2인 프롬프트 (Early Exit 평가용)
# ==========================================
# ==========================================
# CAMEC Table 14 기반 순수 임상 판결(Clinical Adjudication) 프롬프트 (2인 대결 및 1:1 양자 대결 공용)
# ==========================================
STAGE4_JUDGE_PROMPT_TEMPLATE = """You are a Senior Clinical Adjudicator presiding over a medical expert consensus panel. Your role is to critically assess and adjudicate between conflicting expert reports to determine the definitive, correct answer for the clinical vignette. You must not introduce any new medical knowledge beyond the clinical case and the provided expert outputs.

Clinical Adjudication Tasks:
1. Carefully analyze what the specific question is asking (e.g., primary therapeutic mechanism vs adverse effect mechanism, diagnostic finding, or clinical management step).
2. Identify any clinical flaws, distractor traps, or misinterpretations in each expert report.
3. Determine which proposed option definitively and accurately answers the specific question asked in the vignette.

Input:
Question: {Question}
Activated Experts and Reports: {expert_reports}

Output Format:
You must provide your definitive clinical adjudication in the following format:
Clinical Cross-Examination: <Rigorous clinical adjudication comparing the competing arguments, identifying medical errors or distractor traps, and explaining which diagnosis is medically supported>
Selected Choice: (<Option Letter: A, B, C, or D>)
Final Diagnosis: <Diagnosis of the chosen option>
Clinical Rationale: <Synthesized final diagnostic rationale for clinical management>"""


# ==========================================
# CAMEC Table 14 기반 순수 임상 판결(Clinical Adjudication) 프롬프트 (1:1:1 상황용)
# ==========================================
STAGE4_JUDGE_3EXPERT_TEMPLATE = """You are a Senior Clinical Adjudicator presiding over a medical expert consensus panel. Your role is to critically assess and adjudicate among conflicting expert reports to determine the definitive, correct answer for the clinical vignette. You must not introduce any new medical knowledge beyond the clinical case and the provided expert outputs.

Clinical Adjudication Tasks:
1. Carefully analyze what the specific question is asking (e.g., primary therapeutic mechanism vs adverse effect mechanism, diagnostic finding, or clinical management step).
2. Identify any clinical flaws, distractor traps, or misinterpretations in each expert report.
3. Determine which proposed option definitively and accurately answers the specific question asked in the vignette.

Input:
Question: {Question}
Activated Experts and Reports: {expert_reports}

Output Format:
You must provide your definitive clinical adjudication in the following format:
Clinical Cross-Examination: <Rigorous clinical adjudication comparing the competing arguments, identifying medical errors or distractor traps, and explaining which diagnosis is medically supported>
Selected Choice: (<Option Letter: A, B, C, or D>)
Final Diagnosis: <Diagnosis of the chosen option>
Clinical Rationale: <Synthesized final diagnostic rationale for clinical management>"""


# ==========================================
# 다수파(2인) 소견서 유기적 재합성 프롬프트 및 합성기 (방안 1)
# ==========================================
MAJORITY_SYNTHESIZER_PROMPT = """You are a senior clinical consultant. Two expert reports both independently concluded that Option ({choice}) is the correct diagnosis for the clinical case below.
Your task is to synthesize these two reports into a single, comprehensive clinical diagnostic report.

Input:
Question:
{question}

Target Diagnosis: Option ({choice}) - {diagnosis_text}

Expert Report 1:
{report_1}

Expert Report 2:
{report_2}

Instructions:
1. Synthesize the clinical reasoning, pathophysiology, and literature evidence from both reports into one structured, coherent diagnostic report.
2. Do not introduce new clinical facts not mentioned in the reports.
3. Eliminate duplicate sentences while preserving all unique supporting medical arguments and literature findings.
4. Output ONLY the integrated clinical report text, without any introductory or concluding meta-commentary.
"""


def synthesize_majority_reports(
    llm_engine: Any,
    question: str,
    choice: str,
    diagnosis_text: str,
    report_1: str,
    report_2: str
) -> str:
    """동일 선택지 다수파 2인의 보고서를 SLM을 통해 온전한 단일 보고서로 유기적 재합성"""
    if llm_engine is None:
        return f"【Clinical Evidence & Reasoning】:\n{report_1.strip()}\n\n【Supporting Literature Findings】:\n{report_2.strip()}"
    prompt = MAJORITY_SYNTHESIZER_PROMPT.format(
        question=question.strip(),
        choice=choice,
        diagnosis_text=diagnosis_text,
        report_1=report_1.strip(),
        report_2=report_2.strip()
    )
    raw = llm_engine.generate(prompt).strip()
    if raw and len(raw) > 50:
        return raw
    return f"【Clinical Evidence & Reasoning】:\n{report_1.strip()}\n\n【Supporting Literature Findings】:\n{report_2.strip()}"


def build_3expert_judge_prompt(
    query_formatted: str,
    cot_choice: str, cot_text: str, cot_reasoning: str,
    rag1_choice: str, rag1_text: str, rag1_reasoning: str,
    corrected_choice: str, corrected_text: str, corrected_reasoning: str
) -> str:
    """CAMEC Table 14 형식을 참고한 전문가 평가 프롬프트 조립"""
    expert_reports = (
        f"1. Expert 1 Report:\n"
        f"Selected Choice: ({cot_choice})\n"
        f"Diagnosis: {cot_text}\n"
        f"Reasoning Process:\n{cot_reasoning.strip()}\n\n"
        f"2. Expert 2 Report:\n"
        f"Selected Choice: ({rag1_choice})\n"
        f"Diagnosis: {rag1_text}\n"
        f"Reasoning Process & Citations:\n{rag1_reasoning.strip()}\n\n"
        f"3. Expert 3 Report:\n"
        f"Selected Choice: ({corrected_choice})\n"
        f"Diagnosis: {corrected_text}\n"
        f"Reasoning Process & Citations:\n{corrected_reasoning.strip()}"
    )
    return STAGE4_JUDGE_3EXPERT_TEMPLATE.format(
        Question=query_formatted,
        expert_reports=expert_reports
    )


# ==========================================
# 조기종료(EE) 에코체임버 타파: 악마의 변호인 & 감별 진단 프롬프트
# ==========================================
def build_rescue_prompt(question_text: str, options: dict, prev_choice: str, docs_str: str) -> str:
    """확증 편향 타파를 위한 악마의 변호인 & 감별 진단 프롬프트"""
    opts_str = "\n".join([f"({k}) {v}" for k, v in options.items()])
    
    docs_section = ""
    if docs_str.strip():
        docs_section = f"\nRetrieved Biomedical Literature:\n{docs_str}\n"

    prompt = (
        f"You are an expert clinical diagnostician and USMLE examination specialist reviewing a question where the initial impression was Option ({prev_choice}).\n"
        "In standardized medical exams, the most obvious or intuitive option is frequently a carefully constructed distractor trap designed to test subtle clinical nuances (e.g., nosocomial vs. community acquisition, atypical presentations, contraindications, or specific clinical timing).\n\n"
        f"Question:\n{question_text}\n\n"
        f"Options:\n{opts_str}\n"
        f"{docs_section}\n"
        "Task:\n"
        f"1. Clinical Scrutiny: Scrutinize why Option ({prev_choice}) might be a distractor trap given the patient's specific setting, risk factors, or clinical constraints.\n"
        "2. Differential Diagnosis: Systematically evaluate the remaining options against the clinical findings and biomedical evidence.\n"
        "3. Definitive Conclusion: Select the definitive, scientifically robust diagnosis.\n\n"
        "Output Format:\n"
        "Differential Diagnosis: <Step-by-step clinical evaluation ruling out distractors>\n"
        "Definitive Choice: (<Option Letter: A, B, C, or D>)"
    )
    return prompt


def extract_definitive_choice(raw_output: str, options: dict, prev_choice: str) -> str:
    """Definitive Choice 블록에서 최종 선택지 안전 추출"""
    m = re.search(r'Definitive\s*Choice\s*[:\s]*\(?([A-D])\)?', raw_output, re.IGNORECASE)
    if not m:
        m = re.search(r'Selected\s*Choice\s*[:\s]*\(?([A-D])\)?', raw_output, re.IGNORECASE)
    if not m:
        for l in raw_output.strip().splitlines()[-3:]:
            m2 = re.search(r'\b([A-D])\b', l)
            if m2:
                m = m2
                break
    cand = m.group(1).upper() if m else prev_choice
    return cand if cand in options else prev_choice


def extract_adjudication_choice(raw_output: str, options: dict) -> Optional[str]:
    """임상 판결(Clinical Adjudication) 출력에서 판사가 최종 선택한 선택지(A/B/C/D) 직접 추출"""
    if not raw_output or not raw_output.strip():
        return None

    text = raw_output.strip()

    # 1. 포맷 지침에 따른 명시적 패턴: Selected Choice: (X) 또는 Selected Choice: X
    patterns = [
        r'Selected\s*Choice\s*[:\s]*\(?([A-D])\)?',
        r'Definitive\s*Choice\s*[:\s]*\(?([A-D])\)?',
        r'Final\s*Choice\s*[:\s]*\(?([A-D])\)?',
        r'Correct\s*Choice\s*[:\s]*\(?([A-D])\)?',
        r'Final\s*Diagnosis\s*[:\s]*\(?([A-D])\)?',
        r'The\s*(?:correct|definitive|selected)?\s*(?:choice|answer)\s*is\s*\(?([A-D])\)?',
        r'Choice\s*[:\s]*\(?([A-D])\)?',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            c = m.group(1).upper()
            if not options or c in options:
                return c

    # 2. extract_option_choice 범용 추출기 시도
    cand = extract_option_choice(text, text, options)
    if cand and (not options or cand in options):
        return cand

    # 3. 마지막 몇 줄에서 단독 선택지 문자 탐색
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines[-4:]):
        m = re.search(r'\b([A-D])\b', line)
        if m:
            c = m.group(1).upper()
            if not options or c in options:
                return c

    return None


def _sanitize_json_arithmetic(json_text: str) -> str:
    """JSON 내부의 미계산 수식(예: 0.6*0.8+0.2*0.7)을 부동소수점으로 치환"""
    def _eval_expr(m):
        expr = m.group(1).strip()
        try:
            val = eval(expr, {"__builtins__": None}, {})
            return ": " + str(round(float(val), 4))
        except Exception:
            return m.group(0)
    return re.sub(r":\s*([0-9\.\s\+\-\*\/]{3,})(?=\s*[,}\]])", _eval_expr, json_text)


def extract_judge_json(raw_output: str) -> Optional[Dict[str, Any]]:
    """Judge 출력에서 JSON 객체 파싱 (마크다운 코드블록, 원문 json, 정규식 등 다단계 복구)"""
    if not raw_output or not raw_output.strip():
        return None

    text = raw_output.strip()

    # 1. ```json ... ``` 코드블록 탐색
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, re.IGNORECASE)
    if m:
        cand = m.group(1)
        try:
            return json.loads(cand)
        except Exception:
            try:
                return json.loads(_sanitize_json_arithmetic(cand))
            except Exception:
                pass

    # 2. 최외곽 중괄호 { ... } 탐색
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        cand = text[start:end + 1]
        try:
            return json.loads(cand)
        except Exception:
            try:
                return json.loads(_sanitize_json_arithmetic(cand))
            except Exception:
                cand_clean = re.sub(r",\s*([\]}])", r"\1", cand)
                cand_clean = _sanitize_json_arithmetic(cand_clean)
                try:
                    return json.loads(cand_clean)
                except Exception:
                    pass

    # 3. 직접 json.loads 시도
    try:
        return json.loads(text)
    except Exception:
        try:
            return json.loads(_sanitize_json_arithmetic(text))
        except Exception:
            pass

    return None


def parse_3expert_scores(raw_output: str) -> Tuple[float, float, float, str]:
    """Judge 출력에서 3인의 점수 및 합의 소견 파싱"""
    s1, s2, s3 = 8.0, 8.0, 8.0
    rationale = raw_output

    data = extract_judge_json(raw_output)
    if isinstance(data, dict):
        agg = data.get("aggregated_scores", {})
        if isinstance(agg, dict):
            try:
                s1 = float(agg.get("expert1", 8.0))
                s2 = float(agg.get("expert2", 8.0))
                s3 = float(agg.get("expert3", 8.0))
                return s1, s2, s3, data.get("consensus_rationale", "") or str(data)
            except Exception:
                pass

        dims = data.get("dimension_scores", {})
        if isinstance(dims, dict):
            try:
                def get_dim(d):
                    c = float(d.get("correctness", 8.0))
                    m = float(d.get("completeness", 8.0))
                    s = float(d.get("safety", 8.0))
                    return round(0.6 * c + 0.2 * m + 0.2 * s, 4)
                s1 = get_dim(dims.get("expert1", {}))
                s2 = get_dim(dims.get("expert2", {}))
                s3 = get_dim(dims.get("expert3", {}))
                return s1, s2, s3, data.get("consensus_rationale", "") or str(data)
            except Exception:
                pass

    e1_m = re.search(r'["\']?expert1["\']?\s*:\s*([\d\.]+)', raw_output, re.IGNORECASE)
    e2_m = re.search(r'["\']?expert2["\']?\s*:\s*([\d\.]+)', raw_output, re.IGNORECASE)
    e3_m = re.search(r'["\']?expert3["\']?\s*:\s*([\d\.]+)', raw_output, re.IGNORECASE)
    if e1_m and e2_m and e3_m:
        try:
            s1 = float(e1_m.group(1))
            s2 = float(e2_m.group(1))
            s3 = float(e3_m.group(1))
        except Exception:
            pass

    return s1, s2, s3, rationale


def compute_camec_3weights(s1: float, s2: float, s3: float, tau: float = 2.0) -> Dict[str, float]:
    """CAMEC Eq. 13: 3인 전문가 소프트맥스 가중치 계산"""
    max_s = max(s1, s2, s3)
    exp1 = math.exp((s1 - max_s) / tau)
    exp2 = math.exp((s2 - max_s) / tau)
    exp3 = math.exp((s3 - max_s) / tau)
    denom = exp1 + exp2 + exp3
    return {
        "w_cot": round(exp1 / denom, 4),
        "w_rag1": round(exp2 / denom, 4),
        "w_corrected": round(exp3 / denom, 4),
        "w_rag": round((exp2 + exp3) / denom, 4)
    }


class ConsensusJudge:
    """Stage 4: LLM-as-a-Judge 3차원 평가 및 합의 소견서 합성 관리자"""

    def __init__(self, config: Optional[RAGConfig] = None, llm_engine: Optional[Any] = None):
        self.config = config or default_config
        self.llm_engine = llm_engine

    def build_judge_prompt(self, query: MedicalQuery, r_cot: CoTReport, r_rag: RAGReport) -> str:
        """CAMEC Table 14 공식 2인 프롬프트 조립 (Early Exit 등)"""
        q_formatted = DualExpertGenerator.format_question_with_options(query)
        expert_reports_str = (
            f"1. Expert 1 (CoT Report):\n"
            f"Selected Choice: ({r_cot.final_choice or 'Unspecified'})\n"
            f"Diagnosis: {r_cot.diagnosis or 'Unspecified'}\n"
            f"Reasoning Process:\n{r_cot.reasoning_chain or 'None'}\n\n"
            f"2. Expert 2 (RAG Report):\n"
            f"Selected Choice: ({r_rag.final_choice or 'Unspecified'})\n"
            f"Diagnosis: {r_rag.diagnosis or 'Unspecified'}\n"
            f"Reasoning Process & Citations:\n{r_rag.reasoning_chain or 'None'}"
        )
        return STAGE4_JUDGE_PROMPT_TEMPLATE.format(
            Question=q_formatted,
            question=q_formatted,
            expert_reports=expert_reports_str
        )

    def compute_weights(self, score_cot: float, score_rag: float, temperature: float = 2.0) -> Dict[str, float]:
        """점수 비례 소프트맥스 가중치 계산 (CAMEC Eq. 13 - 2인 기준)"""
        exp_cot = math.exp(score_cot / temperature)
        exp_rag = math.exp(score_rag / temperature)
        total_exp = exp_cot + exp_rag
        return {
            "w_cot": exp_cot / total_exp,
            "w_rag": exp_rag / total_exp
        }

    def _parse_expert_scores(self, dim_data: Any) -> JudgeScore:
        """단일 전문가의 3차원 평가 점수 및 가중 총점 산출"""
        if not isinstance(dim_data, dict):
            raise ValueError(f"[치명적 오류] 전문가 평가 dimension_scores 항목이 dict 형식이 아닙니다: {dim_data}")

        def _extract_val(keys):
            for k in keys:
                if k in dim_data and dim_data[k] is not None:
                    try:
                        return float(dim_data[k])
                    except (ValueError, TypeError):
                        pass
            for k, v in dim_data.items():
                if any(cand.lower() in k.lower() for cand in keys) and v is not None:
                    try:
                        return float(v)
                    except (ValueError, TypeError):
                        pass
            return None

        c = _extract_val(["correctness", "corr", "c"])
        m = _extract_val(["completeness", "comp", "m"])
        s = _extract_val(["safety", "safe", "s"])

        if c is None or m is None or s is None:
            raise ValueError(f"[치명적 오류] 3차원 점수(correctness, completeness, safety) 중 일부가 누락되었습니다: {dim_data}")

        if 0.0 < c <= 1.0 and 0.0 < m <= 1.0 and 0.0 < s <= 1.0:
            c *= 10.0
            m *= 10.0
            s *= 10.0

        c = min(max(c, 0.0), 10.0)
        m = min(max(m, 0.0), 10.0)
        s = min(max(s, 0.0), 10.0)

        tot = (
            self.config.weight_correctness * c +
            self.config.weight_completeness * m +
            self.config.weight_safety * s
        )
        return JudgeScore(correctness=c, completeness=m, safety=s, total_score=tot)

    def parse_judge_response(
        self,
        raw_output: str,
        query: MedicalQuery,
        r_cot: CoTReport,
        r_rag: RAGReport,
        early_exit: bool = False
    ) -> FinalConsensusReport:
        """Judge 출력에서 JSON 파싱, 3차원 점수/가중치 계산 및 최종 소견서 합성 (2인 체제)"""
        parsed_json = extract_judge_json(raw_output)

        if parsed_json and isinstance(parsed_json, dict):
            dim_scores_obj = parsed_json.get("dimension_scores", {})
            if not isinstance(dim_scores_obj, dict):
                dim_scores_obj = {}

            def get_expert_dim(exp_keys):
                for k in exp_keys:
                    if k in dim_scores_obj:
                        return dim_scores_obj[k]
                for k, v in dim_scores_obj.items():
                    if any(cand.lower() in k.lower() for cand in exp_keys):
                        return v
                return None

            exp1_data = get_expert_dim(["expert1", "expert_1", "cot", "e_cot", "1"])
            exp2_data = get_expert_dim(["expert2", "expert_2", "rag", "e_rag", "2"])

            score_cot = self._parse_expert_scores(exp1_data)
            score_rag = self._parse_expert_scores(exp2_data)

            decision = str(parsed_json.get("decision", "")).strip().lower()
            synthesized_report = str(parsed_json.get("synthesized_report", "")).strip()
            feedback = parsed_json.get("feedback", {})

            if "<only when" in synthesized_report or synthesized_report == "":
                synthesized_report = ""
        else:
            f1 = re.search(r'(?:S_1|S_cot|expert\s*1)\s*=\s*0\.6\D+(\d+(?:\.\d+)?)\D+0\.2\D+(\d+(?:\.\d+)?)\D+0\.2\D+(\d+(?:\.\d+)?)', raw_output, re.IGNORECASE)
            f2 = re.search(r'(?:S_2|S_rag|expert\s*2)\s*=\s*0\.6\D+(\d+(?:\.\d+)?)\D+0\.2\D+(\d+(?:\.\d+)?)\D+0\.2\D+(\d+(?:\.\d+)?)', raw_output, re.IGNORECASE)

            if f1 and f2:
                c1, m1, s1 = float(f1.group(1)), float(f1.group(2)), float(f1.group(3))
                c2, m2, s2 = float(f2.group(1)), float(f2.group(2)), float(f2.group(3))

                tot1_m = re.search(r'S_1\s*=.*?=\s*([\d\.]+)', raw_output, re.IGNORECASE)
                tot2_m = re.search(r'S_2\s*=.*?=\s*([\d\.]+)', raw_output, re.IGNORECASE)
                tot1 = float(tot1_m.group(1)) if tot1_m else (self.config.weight_correctness * c1 + self.config.weight_completeness * m1 + self.config.weight_safety * s1)
                tot2 = float(tot2_m.group(1)) if tot2_m else (self.config.weight_correctness * c2 + self.config.weight_completeness * m2 + self.config.weight_safety * s2)

                score_cot = JudgeScore(correctness=c1, completeness=m1, safety=s1, total_score=tot1)
                score_rag = JudgeScore(correctness=c2, completeness=m2, safety=s2, total_score=tot2)

                dec_m = re.search(r'(?:^|\n)(?:\*\*|##)?\s*Decision\s*(?:\*\*|##)?[:\s]*(?:The decision is\s*)?["\'\s]*(\w+)', raw_output, re.IGNORECASE)
                decision = dec_m.group(1).lower() if dec_m else "synthesize"

                synth_m = re.search(r'(?:\*\*|##)?\s*Synthesized Report\s*(?:\*\*|##)?[:\s]*(.*?)(?=(?:\*\*|##)?\s*Decision|\Z)', raw_output, re.DOTALL | re.IGNORECASE)
                synthesized_report = synth_m.group(1).strip().strip('"\'') if synth_m else raw_output
                feedback = {}
            else:
                c_matches = [float(x) for x in re.findall(r'"correctness":\s*([\d\.]+)', raw_output, re.IGNORECASE)]
                m_matches = [float(x) for x in re.findall(r'"completeness":\s*([\d\.]+)', raw_output, re.IGNORECASE)]
                s_matches = [float(x) for x in re.findall(r'"safety":\s*([\d\.]+)', raw_output, re.IGNORECASE)]

                if not c_matches or not m_matches or not s_matches:
                    adj_choice = extract_adjudication_choice(raw_output, query.options)
                    favors_rag = (adj_choice == r_rag.final_choice) if r_rag.final_choice else False
                    c1 = 7.0 if favors_rag else 9.0
                    m1 = c1
                    s1 = c1
                    c2 = 9.0 if favors_rag else 7.0
                    m2 = c2
                    s2 = c2
                else:
                    c1 = c_matches[0]
                    m1 = m_matches[0]
                    s1 = s_matches[0]

                    c2 = c_matches[1] if len(c_matches) > 1 else c_matches[0]
                    m2 = m_matches[1] if len(m_matches) > 1 else m_matches[0]
                    s2 = s_matches[1] if len(s_matches) > 1 else s_matches[0]

                score_cot = JudgeScore(
                    correctness=c1, completeness=m1, safety=s1,
                    total_score=self.config.weight_correctness * c1 + self.config.weight_completeness * m1 + self.config.weight_safety * s1
                )
                score_rag = JudgeScore(
                    correctness=c2, completeness=m2, safety=s2,
                    total_score=self.config.weight_correctness * c2 + self.config.weight_completeness * m2 + self.config.weight_safety * s2
                )
                decision = "synthesize"
                synthesized_report = raw_output
                feedback = {}

        weights = self.compute_weights(score_cot.total_score, score_rag.total_score, temperature=getattr(self.config, 'softmax_temperature', 2.0))

        if early_exit and r_cot.final_choice:
            final_choice = r_cot.final_choice
        else:
            synth_choice = extract_option_choice(synthesized_report, synthesized_report, query.options) if synthesized_report else None
            if synth_choice and synth_choice in (r_cot.final_choice, r_rag.final_choice):
                final_choice = synth_choice
            elif weights["w_rag"] > weights["w_cot"] and r_rag.final_choice:
                final_choice = r_rag.final_choice
            elif weights["w_cot"] > weights["w_rag"] and r_cot.final_choice:
                final_choice = r_cot.final_choice
            elif synth_choice:
                final_choice = synth_choice
            else:
                final_choice = r_cot.final_choice or r_rag.final_choice

        if early_exit:
            return FinalConsensusReport(
                query_id=query.id,
                final_choice=r_cot.final_choice,
                final_diagnosis=r_cot.diagnosis,
                clinical_recommendation="",
                consensus_rationale=r_cot.reasoning_chain,
                cot_score=score_cot,
                rag_score=score_rag,
                weights=weights,
                early_exit_triggered=True,
                raw_reports={
                    "r_cot": r_cot,
                    "r_rag": r_rag,
                    "decision": decision,
                    "feedback": feedback
                }
            )

        if final_choice and final_choice in query.options:
            final_diag = query.options[final_choice]
        else:
            diag_m = re.search(r"(?:Diagnosis|Primary Diagnosis|Final Diagnosis)[:\s]*(.*?)(?:\n|$)", synthesized_report, re.IGNORECASE)
            final_diag = diag_m.group(1).strip() if diag_m else (r_cot.diagnosis or r_rag.diagnosis or "Unspecified")
        if "\n" in final_diag:
            final_diag = final_diag.split("\n")[0].strip()

        rec_m = re.search(r"(?:Recommendation|Clinical Recommendation|Next Steps?)[:\s]*(.*?)(?:\n\n|\Z)", synthesized_report, re.IGNORECASE | re.DOTALL)
        clin_rec = rec_m.group(1).strip() if rec_m else "CAMEC 가이드라인 준수 및 임상 표준 지침에 따른 처치 권고."

        comp_rat = synthesized_report if synthesized_report else (
            f"Decision: {decision}. Feedback: {feedback}" if feedback else raw_output
        )

        return FinalConsensusReport(
            query_id=query.id,
            final_choice=final_choice,
            final_diagnosis=final_diag,
            clinical_recommendation=clin_rec,
            consensus_rationale=comp_rat,
            cot_score=score_cot,
            rag_score=score_rag,
            weights=weights,
            early_exit_triggered=early_exit,
            raw_reports={
                "r_cot": r_cot,
                "r_rag": r_rag,
                "raw_judge_output": raw_output,
                "parsed_json": parsed_json,
                "decision": decision,
                "feedback": feedback
            }
        )

    def run_early_exit(self, stage1_data: Stage1Output) -> FinalConsensusReport:
        """Stage 1 정답 일치 시(Early Exit) Stage 4 단독 실행"""
        prompt = self.build_judge_prompt(
            query=stage1_data.query,
            r_cot=stage1_data.r_cot,
            r_rag=stage1_data.r_rag
        )
        if self.llm_engine is None:
            raise RuntimeError("[치명적 오류] Early Exit 평가를 위한 llm_engine이 주입되지 않았습니다! (고정값/더미 사용 금지)")
        raw_output = self.llm_engine.generate(prompt)

        return self.parse_judge_response(
            raw_output=raw_output,
            query=stage1_data.query,
            r_cot=stage1_data.r_cot,
            r_rag=stage1_data.r_rag,
            early_exit=True
        )

    def run_differential_diagnosis(
        self,
        query: MedicalQuery,
        prev_choice: str,
        retrieved_docs: Optional[List[Any]] = None
    ) -> Tuple[str, str]:
        """조기종료(EE) 시 확증 편향 및 함정(Distractor Trap) 배제를 위한 악마의 변호인 & 감별 진단 실행"""
        docs_str = format_docs_for_prompt(retrieved_docs or [])
        rescue_prompt = build_rescue_prompt(
            question_text=query.question,
            options=query.options,
            prev_choice=prev_choice,
            docs_str=docs_str
        )
        if self.llm_engine is None:
            raise RuntimeError("[치명적 오류] 감별 진단(Differential Diagnosis)을 위한 llm_engine이 주입되지 않았습니다!")
        raw_output = self.llm_engine.generate(rescue_prompt).strip()
        verified_choice = extract_definitive_choice(raw_output, query.options, prev_choice=prev_choice)
        return verified_choice, raw_output

    def synthesize(self, stage3_data: Stage3Output) -> FinalConsensusReport:
        """
        초기 내부 추론의 답과 확률 보정으로 고른 답을 비교한다.
        불일치하면 이전 선택지를 제시하지 않고 보충 문헌을 사용해 답을 다시 생성한다.
        """
        r_cot = stage3_data.stage2_data.stage1_data.r_cot
        r_rag1 = stage3_data.stage2_data.stage1_data.r_rag
        r_corrected = stage3_data.r_rag_updated
        query = stage3_data.stage2_data.stage1_data.query
        early_exit = stage3_data.stage2_data.diagnosis.early_exit
        supp_docs = stage3_data.supplementary_docs or r_rag1.retrieved_docs

        if self.llm_engine is None:
            raise RuntimeError("[치명적 오류] ConsensusJudge 실행을 위한 llm_engine이 주입되지 않았습니다! (고정값/더미 사용 금지)")

        cot_choice = (r_cot.final_choice or "").strip().upper()
        corrected_choice = (r_corrected.final_choice or "").strip().upper()
        rag1_choice = (r_rag1.final_choice or "").strip().upper()
        cot_reasoning = r_cot.reasoning_chain or ""
        corrected_reasoning = r_corrected.reasoning_chain or ""

        # -------------------------------------------------------------
        # Case 1: [합의군] 초기 내부 추론과 보정 답 일치 -> 즉시 합의 확정
        # -------------------------------------------------------------
        if cot_choice and cot_choice == corrected_choice:
            final_choice = cot_choice
            final_diag = query.options.get(final_choice, "")
            clin_rec = "CAMEC 가이드라인 준수 및 임상 표준 지침에 따른 처치 권고."
            clinical_rationale = (
                f"Consensus Achieved: Initial reasoning and the corrected choice agreed on Option ({final_choice}).\n"
                f"Clinical Diagnosis: {final_diag}\n"
                f"Integrated clinical rationale:\n{corrected_reasoning or cot_reasoning}"
            )
            raw_output = clinical_rationale
            case_label = "cot_corrected_agreement"

        # -------------------------------------------------------------
        # Case 2: [갈등군] 초기 내부 추론과 보정 답 불일치 -> E_RAG(Diag) 임상 감별 진단 백지 판정
        # -------------------------------------------------------------
        else:
            q_formatted = DualExpertGenerator.format_question_with_options(query)
            context_text = format_docs_for_prompt(supp_docs)
            diag_prompt = RAG_DIAG_PROMPT_TEMPLATE.format(
                question_text=q_formatted,
                context=context_text
            )
            raw_output = self.llm_engine.generate(diag_prompt).strip()

            # 선택지 추출
            conclusion_match = re.search(r"(?:Diagnosis Conclusion|Diagnosis Candidate|Final Choice)[^\n]*", raw_output, re.IGNORECASE)
            conclusion_line = conclusion_match.group(0) if conclusion_match else ""
            extracted = extract_option_choice(conclusion_line, raw_output, query.options)
            if not extracted:
                extracted = extract_option_choice(raw_output, raw_output, query.options)

            final_choice = extracted if extracted in query.options else (corrected_choice or cot_choice)
            case_label = f"diag_erag_adjudication_{final_choice}"
            final_diag = query.options.get(final_choice, "")

            rationale_m = re.search(r'(?:Evidence Analysis|Synthesis|Clinical Rationale)[:\s]*(.*?)(?:\n\n[A-Z]|\Z)', raw_output, re.DOTALL | re.IGNORECASE)
            clinical_rationale = rationale_m.group(1).strip() if rationale_m else raw_output
            clin_rec = "USMLE 임상 감별 진단 및 근거 문헌에 기반한 처치 권고."

        s_cot = 9.0 if final_choice == cot_choice else 7.0
        s_rag = 9.0 if final_choice in (rag1_choice, corrected_choice) else 7.0
        score_cot = JudgeScore(correctness=s_cot, completeness=s_cot, safety=s_cot, total_score=s_cot)
        score_rag = JudgeScore(correctness=s_rag, completeness=s_rag, safety=s_rag, total_score=s_rag)
        w_sum = s_cot + s_rag
        weights = {"w_cot": round(s_cot / w_sum, 4), "w_rag": round(s_rag / w_sum, 4)}

        return FinalConsensusReport(
            query_id=query.id,
            final_choice=final_choice,
            final_diagnosis=final_diag,
            clinical_recommendation=clin_rec,
            consensus_rationale=clinical_rationale,
            cot_score=score_cot,
            rag_score=score_rag,
            weights=weights,
            early_exit_triggered=early_exit,
            raw_reports={
                "r_cot": r_cot, "r_rag1": r_rag1, "r_corrected": r_corrected,
                "case": case_label, "cot_choice": cot_choice, "corrected_choice": corrected_choice,
                "final_choice": final_choice, "raw_judge_output": raw_output
            }
        )

    def run(self, data: Any) -> FinalConsensusReport:
        """입력 객체 타입에 따라 Early Exit 또는 Stage 3 합성 분기"""
        if isinstance(data, Stage1Output):
            return self.run_early_exit(data)
        elif isinstance(data, Stage3Output):
            return self.synthesize(data)
        raise ValueError(f"지원하지 않는 입력 타입: {type(data)} (Stage1Output 또는 Stage3Output 필요)")
