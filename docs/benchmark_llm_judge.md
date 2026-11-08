# Shared LLM benchmark judge

The four benchmark runners use `data_test/llm_judge.py` to ask the same LLM
to decide whether the system's answer matches the reference. The LLM receives
the question, final answer, gold value and unit, and rounding policy. Python
validates the verdict schema and saves it; it does not compare the values.

The judge is instructed to require a final numeric answer, compare values after
ROUND_HALF_UP rounding, and consider equivalent units or a unit implied by the
question. A formula without a final numeric answer is not sufficient. LLM
judgments can be inconsistent, so inspect reasons and audit a sample manually.

To rejudge the four existing result files without rerunning the systems:

```powershell
cd "D:\Đồ án tốt nghiệp\My_Thesis\VietFinDocAgent"
python .\data_test\rejudge_benchmarks.py --output .\data_test\llm_judge_results_new.jsonl
```

Each successful source answer incurs an LLM request; source workflow failures
are recorded as `source_failed`, not as judged answers. A failed LLM judgment
is saved as `evaluation_failed` and is retried when the same command is resumed.
The source files are not changed. The new JSONL records the verdict, reason,
judge version, model, provider, token limit, input fingerprint and judge time.
Resumption rejects changed inputs or judge configuration: use a new output file.

The judge reads the `LLM_EVALUATION_*` settings in the VietFinDocAgent `.env`,
with the same generic `LLM_*` fallbacks as the existing LangGraph configuration.
For example, set `$env:LLM_EVALUATION_MODEL="gpt-4.1-mini"` in PowerShell before
running to override the model for that session. Use the same model for all four
systems and record it when reporting results.

Old benchmark files use different judging methods and cannot be resumed by the
updated runners; use a new output path or the rejudging command above. The
judge time is separate from original system response time in rejudged results.
