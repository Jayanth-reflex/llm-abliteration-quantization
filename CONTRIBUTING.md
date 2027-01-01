# Contributing

Bug reports, fixes, documentation and new paper implementations are welcome.

## Setup

```bash
git clone https://github.com/Jayanth-reflex/llm-abliteration-quantization
cd llm-abliteration-quantization
pip install -r requirements.txt pytest
python -m pytest tests/
```

The tests use tiny random models. They need no downloads and no GPU, and they also run on every pull request.

## Pull requests

1. Open an issue first for anything larger than a small fix.
2. Create a branch from `main`, and keep each commit to one logical change. Commit messages look like `fix(qlora): short summary`.
3. Add or update a test for every change in behavior.
4. Update the docs and the "Unreleased" section of [CHANGELOG.md](CHANGELOG.md).

## Code

- Follow PEP 8 and the style of the file you are editing.
- Add type hints and docstrings to public functions.
- Keep changes small. Do not reformat code that you are not changing.

## Research claims

- Link the paper for every method, and say where the code differs from it.
- Do not add a benchmark number without the script, model, hardware and library versions that produced it, or a link to the source.
- Mark work that does not exist yet as planned.

## Useful areas

- Evaluation: a larger refusal test set, and measurements before and after quantization
- Quantization methods from the [roadmap](ROADMAP.md)
- Testing on CUDA and on more than one GPU
- Tutorials

## Conduct

Be respectful, give constructive feedback, welcome people of all backgrounds, and credit the work of others.

## Questions

Use [GitHub issues](https://github.com/Jayanth-reflex/llm-abliteration-quantization/issues).
