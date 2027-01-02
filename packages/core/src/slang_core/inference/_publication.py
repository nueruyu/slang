"""Publish evaluated changes without deciding which answer to return."""


def publish(stage):
    if stage.duplicate or not any(p.has_updates for p in stage.parents):
        return False, frozenset(), False
    rows = list(stage.worlds())
    order = {id(parent.path.patch): i for i, parent in enumerate(stage.parents)}
    rows.sort(key=lambda row: order[id(row[0])])
    # The branch views include earlier inputs. Publication may already
    # have moved unanimous preceding changes into the common prefix.
    prefix = dict(stage.memory.heap.facts())
    rows = [
        (
            frozenset(
                (k, v)
                for k, v in before
                if k in stage.prefix or k not in prefix or prefix[k] != v
            ),
            edit,
            support,
        )
        for before, edit, support in rows
    ]
    subjects = {subject for parent in stage.parents for subject in parent.subjects}
    changes = stage.memory.advance(rows, subjects=subjects)
    if stage.observation_id is not None:
        stage.memory.observation_ids.add(stage.observation_id)
    return True, changes, len({edit for _, edit, _ in rows}) > 1
