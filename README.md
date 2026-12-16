# Training a grounding judge for insurance RAG

Train a classifier to check whether retrieved insurance policy text
supports a generated answer. The offline demo creates synthetic examples,
keeps labels only when three heuristic judges agree, then trains a TF-IDF
and logistic regression classifier. It serves predictions through an
OpenAI-compatible endpoint.

## Pipeline

![Training a grounding judge for insurance RAG · Architecture and data flow](docs/architecture.svg)

1. **Domain decomposition** — split the domain (insurance) into sub-areas.
2. **Synthetic data generation** — sample (context, answer) examples per sub-area. `judge_pipeline/generate_data.py`
3. **Debate arena** — multiple judges score each example; keep examples when all three agree. `judge_pipeline/debate_arena.py`
4. **Train the small judge** on the refined set. `judge_pipeline/train_judge.py`
5. **Serve** via an OpenAI-compatible `/v1/chat/completions` endpoint. `judge_pipeline/serve.py`

The two output labels are `grounded` and `ungrounded`. The demonstration
uses heuristic judges and a conventional classifier, so the pipeline
requires no language model or API key. See `build_model()` in
[judge_pipeline/train_judge.py](judge_pipeline/train_judge.py) for the
classifier definition.

## Run

```bash
pip install -r requirements.txt
python run_pipeline.py                     # generate -> arena -> train (~seconds)
uvicorn judge_pipeline.serve:app --port 8000
```

Query it like any OpenAI-compatible model:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "CONTEXT: The policy'"'"'s collision deductible is $500.\nANSWER: According to your policy, the collision deductible is $1,000,000."}]
}'
```

## Links

- Production-grade version of this idea: https://github.com/plurai-ai/plurai-plugins
