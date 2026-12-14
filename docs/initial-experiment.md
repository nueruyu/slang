# Initial experiment

The original minimal-world task was location-related dialogue. The previous
implementation used ordered composition schemas and explicit assignments and
queries; those operations made the expected answers deterministic and did not
test the intended general inference mechanism. They have been removed.

The current experiment supplies the same small vocabulary and actual observed
dialogue sequences. At every step the engine predicts an output concept or
completion from semantic and temporal context similarity.

```sh
uv run slang examples/minimal-world/knowledge.json --trace
```

Try a question with no prior observation, then observe a move and ask again.
The example corpus includes both of these trajectories. Reproducing them
demonstrates context-sensitive continuation prediction, not autonomous
acquisition of location inference.

The structured spatial-world fixture includes unseen combinations and separate
gold output cases. It is intentionally diagnostic: previously correct answers
can now fail because no specialized evaluator is available. Keep the gold
outputs unchanged and inspect the candidate evidence and scores before
adjusting the data or model. See [evaluation](evaluation.md).
