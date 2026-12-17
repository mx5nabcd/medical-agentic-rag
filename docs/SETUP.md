# 환경 설정과 실행

평가 클라이언트는 Linux, Python 3.11, JDK 21을 사용합니다. vLLM 서버는 별도 환경에서 실행합니다. 아래 명령은 저장소 루트 기준입니다.

## 평가 데이터 준비

```bash
python -m pip install -r requirements.txt
java -version
```

`JAVA_HOME`은 JDK 21 설치 위치로 설정합니다. PyTorch는 GPU의 CUDA 환경과 호환되는 빌드를 사용합니다.

| 데이터 | 평가 분할 | 준비 방법 |
| --- | --- | --- |
| [MedQA](https://github.com/jind11/MedQA) | 영어 4지선다 test | 배포본의 `questions/US/4_options/test.jsonl`을 사용합니다. |
| [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa) | validation | 정답 번호를 0–3에서 1–4로 변환합니다. |
| [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | test 중 Health | Health 문항을 선택한 뒤 보기에 A부터 기호를 부여합니다. |

```bash
python tools/prepare_benchmarks.py medqa --medqa-input data/MedQA/questions/US/4_options/test.jsonl
python tools/prepare_benchmarks.py medmcqa
python tools/prepare_benchmarks.py mmlu_pro_health
```

결과는 `data/medqa_test.json`, `data/medmcqa_test.json`, `data/mmlu_pro_health_test.json`에 저장됩니다. 앞의 두 파일은 JSONL이며 마지막 파일은 JSON 배열입니다.

## 문헌 검색 인덱스

[MedRAG](https://github.com/gzxiong/MedRAG)의 Textbooks, StatPearls, PubMed 코퍼스를 준비합니다. 아래 예시는 각 코퍼스의 JSONL 청크를 `corpora/<코퍼스>/chunk/`에 둘 때 사용하는 명령입니다. BM25는 `contents` 필드를 색인하고 [MedCPT](https://huggingface.co/ncbi/MedCPT-Cross-Encoder)는 저장된 원문의 `title`과 `content`를 사용합니다.

```bash
for corpus in textbooks statpearls pubmed; do
  python -m pyserini.index.lucene \
    --collection JsonCollection --input "corpora/$corpus/chunk" \
    --index "indexes/${corpus}_pyserini" --generator DefaultLuceneDocumentGenerator \
    --threads 8 --storeRaw
done
```

기존 인덱스는 `TEXTBOOKS_INDEX_PATH`, `STATPEARLS_INDEX_PATH`, `PUBMED_INDEX_PATH`로 지정할 수 있습니다. MedCPT 가중치는 최초 로드 시 내려받습니다. 로컬 가중치는 `MEDCPT_RERANKER`로 지정합니다. 재순위화 실패 시 BM25 결과를 사용하므로 논문 조건을 재현할 때에는 로그에서 MedCPT가 정상 작동했는지 확인합니다.

## 모델 서버

보충 검색 후 Qwen의 첫 출력 토큰을 문항에 있는 선택지 기호로 제한합니다. vLLM 0.19.1 기준으로 Qwen 서버에서 `/tokenize`, `/detokenize`, `/v1/completions`와 `raw_logprobs`를 사용합니다. MedGemma의 초기 응답에는 이 제한을 적용하지 않습니다.

단일 8B 구성은 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) 서버 하나를 사용합니다.

```bash
vllm serve Qwen/Qwen3-8B --host 127.0.0.1 --port 8000 \
  --logprobs-mode raw_logprobs --max-logprobs 20 \
  --max-model-len 8192 --gpu-memory-utilization 0.75
```

두 4B 구성으로 바꾸려면 8B 서버를 종료한 뒤 [MedGemma](https://huggingface.co/google/medgemma-1.5-4b-it)와 [Qwen](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)을 각각 별도 터미널에서 실행합니다. MedGemma 가중치에는 모델 배포처의 접근 권한이 필요합니다. GPU 메모리 할당 비율은 사용 가능한 메모리에 맞춰 조정합니다.

```bash
vllm serve google/medgemma-1.5-4b-it --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.35
```

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --host 127.0.0.1 --port 8001 \
  --logprobs-mode raw_logprobs --max-logprobs 20 \
  --max-model-len 8192 --gpu-memory-utilization 0.35
```

선택지 기호의 확률은 출력 제한을 적용하기 전에 구하며, 선택지끼리 다시 정규화하지 않습니다. 상위 20개 토큰에 없는 기호는 같은 입력에서 해당 기호만 허용해 원래 로그확률을 확인합니다. 이때 강제로 출력한 기호는 답으로 쓰지 않습니다. 원래 확률을 확인할 수 없으면 해당 문항에서 오류를 보고합니다.

## 평가 실행

각 서버 구성에서 같은 MedQA 문항 세 개를 평가하는 예입니다.

```bash
# 단일 8B 서버
python verify_stage1.py --data medqa --num_samples 3 --mode full --workers 3 \
  --output result/system1_medqa_sample.jsonl --log result/system1_medqa_sample.txt
```

```bash
# 두 4B 서버
python run_4b_dual_full_pipeline.py --data_path data/medqa_test.json --limit 3 \
  --workers 3 --output_file result/system2_medqa_sample.jsonl --log_file result/system2_medqa_sample.log
```

전체 평가에서는 단일 8B의 `--num_samples 3`을 `--all`로 바꾸고 두 4B의 `--limit 3`을 생략합니다. 두 시스템 모두 `--workers 32`로 평가했습니다. 다른 데이터로 바꿀 때는 단일 8B의 `--data` 또는 두 4B의 `--data_path`를 변경합니다. 문항별 결과는 JSONL에 추가되므로, 모델이나 설정을 바꿀 때는 새 출력 파일을 사용합니다.

전체 파이프라인의 JSONL에는 보정 방식(`option_scoring_method`)과 문항별 보정 내역(`option_scoring`)이 기록됩니다. 두 조건의 선택지별 로그확률, 선택한 답, 비교 대안 및 확률비를 확인할 수 있습니다. 두 4B 모델이 처음부터 같은 답을 고르면 보정을 생략하므로 `option_scoring`은 `null`입니다. 보정 방식이 다른 이전 JSONL에는 이어 쓸 수 없습니다.
