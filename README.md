# fasttrain

Unsloth 위에 얹어 쓰는 **T4 특화 학습 처리량 튜너**. Unsloth를 대체하지 않고, Unsloth가 못 건드리는 "설정 영역"을 실측으로 최적화한다.

## Colab 사용법 (T4)

```python
# 1) Unsloth 먼저 (torch/transformers 버전은 여기서 맞춰짐)
!pip install unsloth

# 2) fasttrain (GitHub 링크로 설치)
!pip install "git+https://github.com/<내아이디>/fasttrain.git"
```

```python
import fasttrain          # 반드시 transformers/trl보다 먼저!
fasttrain.train(
    model="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    data="/content/dataset.jsonl",      # {"messages":[...]} 한 줄에 하나
    epochs=2,
)
```

CLI로도 가능: `!fasttrain --model ... --data ... --epochs 2`

## 하는 일
1. **데이터 길이 분포 분석** -> max_seq를 p98 기준으로 자동 축소 (불필요하게 긴 seq가 T4에선 가장 큰 낭비)
2. **후보 설정 실측**: 체크포인팅 on/off x 마이크로배치를 실제로 4~5 step씩 돌려 tokens/s가 가장 높은 설정 선택 (OOM이면 자동 제외)
3. **T4 대응**: bf16 대신 fp16, FlashAttention2 시도 안 함 (Turing 미지원), 8bit AdamW
4. **시퀀스 패킹**으로 padding 낭비 제거
5. 선택 결과를 `outputs/.../fasttrain_choice.json`에 저장

## 속도 비교할 때 주의
`it/s`는 step당 토큰 수가 같을 때만 비교할 수 있다. 배치/accum/seq를 줄이면 it/s는 오르지만 학습은 안 빨라진다.
이 도구는 `effective_batch`를 고정하고 **tok/s**를 같이 출력한다. 비교는 tok/s로 할 것.

## 한계
- 패킹은 FlashAttention 없이는 패킹된 샘플끼리 attention이 섞일 수 있다(품질 영향은 보통 작음). 신경 쓰이면 `pack=False`.
- 후보 실측마다 모델을 다시 로드하므로 튜닝에 수 분이 걸린다. 한 번 정해진 설정은 `fasttrain_choice.json`에 남으니 재사용하면 된다.

## GitHub에 올리기
```bash
cd fasttrain-repo
git init && git add . && git commit -m "init fasttrain"
git branch -M main
git remote add origin https://github.com/<내아이디>/fasttrain.git
git push -u origin main
```
