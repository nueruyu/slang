# Initial experiment

The minimal world defines explicit properties of objects, locations and
communication, along with a small set of abstract temporal associations.
No concrete input/output dialogue is stored as knowledge. The evaluation
cases are separate data, never read by inference.

```sh
uv run slang examples/minimal-world/knowledge.json --trace
uv run python -m evals.run examples/minimal-world/knowledge.json
```

The five cases ask whether a specific location can be predicted from
observation history, including an origin/destination distinction, an
interleaved other object, repeated observations and a question with only
unrelated evidence. The expected responses are short concepts (a location
or uncertainty), not fixed sentence realizations.

Success would demonstrate that the particular abstract associations and
context support suffice for this controlled fixture. It would not establish
general deduction, world-state consistency, natural-language generation or
efficient inference at scale. The spatial-world evaluation retains its older
103 exact-output expectations for comparison; those longer canonical strings
may no longer be produced by the new model.
