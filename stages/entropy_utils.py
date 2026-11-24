"""
MA-RAG (ICML 2026) Equation 5: Intrinsic Uncertainty (Shannon Entropy) 계산 모듈
고정값/더미값 절대 사용 금지 (실패 시 즉시 예외 발생)
"""
import math
from typing import List, Dict, Any, Tuple

def compute_q_int(logprobs_data: List[Dict[str, Any]]) -> Tuple[float, float]:
    """
    MA-RAG Equation 5:
    Q_int(a) = - (1 / L) * sum_{i=1}^L entropy(P(x_i | x_{<i}, S_t))
    entropy(P) = - sum_{w in V} P(w) * log P(w)

    반환:
        q_int: 음수 부호가 적용된 최종 품질 점수 (-mean_entropy)
        mean_entropy: 시퀀스 평균 섀넌 엔트로피 (불확실성 지표)
    """
    if not logprobs_data:
        raise ValueError("[치명적 오류] logprobs_data가 비어 있습니다! Ollama가 logprobs를 반환하지 않았습니다. (고정값/더미값 사용 금지 원칙)")

    total_entropy = 0.0
    L = len(logprobs_data)

    for idx, item in enumerate(logprobs_data):
        top_list = item.get("top_logprobs")
        if not top_list:
            lp = item.get("logprob")
            if lp is None:
                raise ValueError(f"[치명적 오류] 토큰 #{idx}에 유효한 logprob/top_logprobs가 누락되었습니다!")
            p = math.exp(lp)
            ent_i = - p * lp if p > 0 else 0.0
        else:
            probs = [math.exp(cand["logprob"]) for cand in top_list]
            sum_p = sum(probs)
            if sum_p <= 0:
                raise ValueError(f"[치명적 오류] 토큰 #{idx}의 상위 후보 확률 합이 0 이하입니다: {sum_p}")
            norm_probs = [p / sum_p for p in probs]
            ent_i = -sum(p * math.log(p) for p in norm_probs if p > 0)

        total_entropy += ent_i

    mean_entropy = total_entropy / L
    q_int = - mean_entropy
    return q_int, mean_entropy
