"""Lower structured control flow into TorchLean's IR.

An importer records a program as a list of internal nodes (the input of ``_artifact.lower``) and a
region: an ordered list whose items are node indices and control-flow operations. A ``Cond`` is a
conditional branch and a ``Loop`` is a while loop or a counted loop (a scan), and each holds
regions of its own. Regions are lexically scoped, so a nested region may read a value defined in
an enclosing region directly.

Lowering groups each maximal run of consecutive nodes into a basic block, a straight-line typed
artifact written by ``_artifact.lower``, and maps the control-flow operations to the forms of
Lean's ``IR.Flow``: ``block``, ``skip``, ``seq``, ``cond``, ``scan`` and ``while``. The resulting
artifact, ``{"format": ..., "version": ..., "fuel": n, "flow": F}``, is decoded by Lean's
``FlowArtifact.ofJson`` into an ``IR.FlowArtifact``.

``Flow.eval`` runs a flow on a state, a list of values, and a block sees only its input state. So
every value that crosses a region boundary must travel in the state. A backward liveness analysis
(``_Lowering.live`` and ``_Lowering.through``) computes the state at each boundary: the values
live there, meaning those that a later part of the program still reads. Constants are the
exception: liveness ignores them, so no block receives a constant as an input, and a block that
reads one, or must place one in its output state, emits its own copy (``_Lowering.block``).

The module has three entry points:

- ``prune`` is dead-code elimination over regions. It removes the nodes and the control-flow
  operations whose values are never used, so that every node placed in a block contributes to that
  block's outputs.
- ``flat`` handles programs that need no control flow. When the region holds no control-flow
  operation, or all of them are dead, it returns a node list for ``_artifact.lower``, which writes
  the plain artifact without control flow. Otherwise it returns ``None``.
- ``lower`` writes the flow artifact for the remaining programs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import numbers
from typing import Any

from . import _artifact

# The default fuel: the largest number of iterations a while loop may run each time it is
# entered. Lean's `Flow.eval` fails a loop whose test still holds when its fuel runs out.
FUEL = 1 << 16


def natural(fuel: Any) -> int:
    """Validate ``fuel`` and return it as a Python ``int`` that ``json`` can serialize.

    Lean's ``FlowArtifact.ofJson`` requires a natural number, so ``fuel`` must be a nonnegative
    ``numbers.Integral``, such as a Python or numpy integer. Booleans, tensors and one-element
    arrays are rejected with ``TypeError``, and negative integers with ``ValueError``."""
    if isinstance(fuel, bool) or not isinstance(fuel, numbers.Integral):
        raise TypeError(f"fuel must be a nonnegative integer, not {type(fuel).__name__}")
    number = int(fuel)
    if number < 0:
        raise ValueError(f"fuel must be a nonnegative integer, not {number}")
    return number


@dataclass
class Loop:
    """A loop with carried state: a while loop (Lean's ``whileLoop``) when ``test`` is a region,
    or a counted loop of ``length`` iterations (Lean's ``scan``) when ``test`` is ``None``.

    Inside the regions the carried values are the nodes ``slots``, initialized from ``init``. Each
    iteration of ``body`` computes their next values ``results``, and the while loop continues as
    long as the Boolean scalar ``holds`` computed by ``test`` is true. After the loop the final
    carried values are the nodes ``outs``."""
    slots: list[int]
    init: list[int]
    body: list
    results: list[int]
    outs: list[int]
    test: list | None = None
    holds: int | None = None
    length: int = 0


@dataclass
class Cond:
    """A conditional (Lean's ``cond``) that selects a branch by the scalar ``index``: JAX's
    integer branch index, or PyTorch's Boolean predicate (``_hop.lower``).

    Branch ``k`` is the region ``branches[k]`` and computes the values ``results[k]``. After the
    conditional, the nodes ``outs`` hold the results of the branch that ran."""
    index: int
    branches: list[list]
    results: list[list[int]]
    outs: list[int]


def prune(nodes: list, items: list, exit: list[int]) -> list:
    """Dead-code elimination: the region ``items`` restricted to what contributes to ``exit``.

    A backward pass tracks the live values, starting from ``exit``. It keeps a node only if a later
    item reads it, and a control-flow operation only if at least one of its ``outs`` is live. This
    is the rule that JAX's ``pe.dce_jaxpr`` applies to equations without effects
    (``_default_dce_rule`` and ``_cond_dce_rule``, jax/_src/interpreters/partial_eval.py:1236 and
    jax/_src/lax/control_flow/conditionals.py:823 in JAX 0.11.1). A control-flow operation that is
    kept keeps all of its results, and its regions are pruned recursively against them: a cond's
    branches against their results, a loop's body against its next carried values and its test
    against ``holds``. Every remaining node therefore contributes to the exit values of its
    region, though a result of a kept operation may itself be unused."""
    live, kept = set(exit), []
    for item in reversed(items):
        if isinstance(item, int):
            if item in live:
                kept.append(item)
                live |= set(nodes[item].get("parents", []))
        elif live & set(item.outs):
            if isinstance(item, Cond):
                item = replace(item, branches=[prune(nodes, branch, results) for branch, results
                                               in zip(item.branches, item.results)])
            else:
                item = replace(item, body=prune(nodes, item.body, item.results),
                               test=None if item.test is None else
                               prune(nodes, item.test, [item.holds]))
            kept.append(item)
            live = (live - set(item.outs)) | _reads(nodes, item)
    kept.reverse()
    return kept


def _reads(nodes: list, flow: Loop | Cond) -> set[int]:
    # The free variables of `flow`: the values of enclosing regions that it reads, namely a
    # cond's index or a loop's initial values, and whatever its regions read from outside.
    def region(items: list, exit: list[int]) -> set[int]:
        reads = set(exit)
        for item in reversed(items):
            if isinstance(item, int):
                reads.discard(item)
                reads |= set(nodes[item].get("parents", []))
            else:
                reads = (reads - set(item.outs)) | _reads(nodes, item)
        return reads

    if isinstance(flow, Cond):
        return {flow.index}.union(*(region(branch, results)
                                    for branch, results in zip(flow.branches, flow.results)))
    inner = region(flow.body, flow.results)
    if flow.test is not None:
        inner |= region(flow.test, [flow.holds])
    return set(flow.init) | (inner - set(flow.slots))


def flat(nodes: list, region: list, input_ids: list[int],
         output_ids: list[int]) -> tuple[list, dict[int, int]] | None:
    """The node list for a plain artifact of ``_artifact.lower``, when ``region`` needs no
    control flow, and a map from old node indices to new ones; ``None`` otherwise.

    ``region`` is the top-level region of a whole program from the inputs ``input_ids`` to the
    outputs ``output_ids``. A region with no control-flow operation returns every node at its
    original index, without pruning. Otherwise the region is pruned (``prune``). If a control-flow
    operation is still live, the result is ``None`` and the caller uses ``lower``. If none is,
    the result is the inputs and the surviving nodes, in their original order and renumbered;
    the nodes of the dropped regions are gone."""
    if all(isinstance(item, int) for item in region):
        return nodes, {index: index for index in range(len(nodes))}
    items = prune(nodes, region, output_ids)
    if not all(isinstance(item, int) for item in items):
        return None
    keep = sorted(set(input_ids) | set(items))
    number = {j: k for k, j in enumerate(keep)}
    return [dict(nodes[j], id=number[j], parents=[number[i] for i in nodes[j].get("parents", [])])
            for j in keep], number


class _Lowering:
    def __init__(self, nodes: list, table: dict):
        self.nodes, self.table = nodes, table
        # For each value, the first block that holds it and its `[step, output]` reference in
        # that block; and the number of blocks written so far. Blocks are numbered in the order
        # of Lean's `Flow.blocks`.
        self.where: dict[int, tuple[int, list[int]]] = {}
        self.blocks = 0

    def kept(self, values: Any) -> set[int]:
        # The values among `values` that a state carries. Constants are excluded, since each
        # block that reads one emits its own copy.
        return {j for j in values if self.nodes[j]["kind"] != "const"}

    def live(self, items: list, exit: list[int]) -> set[int]:
        """Backward liveness: the non-constant values live on entry to the region ``items``,
        given that ``exit`` is live at its end."""
        live = self.kept(exit)
        for item in reversed(items):
            if isinstance(item, int):
                live.discard(item)
                live |= self.kept(self.nodes[item].get("parents", []))
            else:
                live = self.kept(self.head(item)) | set(self.through(item, live))
        return live

    @staticmethod
    def head(flow: Loop | Cond) -> list[int]:
        # The leading values of the state on entry to a flow: a loop's initial carried values or
        # a cond's index.
        return flow.init if isinstance(flow, Loop) else [flow.index]

    def through(self, flow: Loop | Cond, after: set[int]) -> list[int]:
        """The values that pass through ``flow`` in its state, after its head, given that
        ``after`` is live after it: the values live after it other than its outputs, and the
        values of enclosing regions that its regions read. A loop carries them unchanged through
        every iteration; a cond hands them to the selected branch."""
        if isinstance(flow, Loop):
            inner = self.live(flow.body, flow.results)
            if flow.test is not None:
                inner |= self.live(flow.test, [flow.holds])
            inner -= set(flow.slots)
        else:
            inner = set().union(*(self.live(branch, results)
                                  for branch, results in zip(flow.branches, flow.results)))
        return sorted((after - set(flow.outs)) | inner)

    def region(self, items: list, entry: list[int], exit: list[int]) -> list:
        """The flow of the region ``items``, from the state ``entry`` to the state ``exit``.

        The region is split into runs of nodes and control-flow operations. A backward pass
        computes, for each control-flow operation, the values passing through it (``through``)
        and the values that follow its outputs in the state after it: for a loop all the passing
        values, for a cond only those live after it. The state before the operation is its head
        followed by the passing values. A forward pass then turns each run into one basic block
        from the current state to the next required state. An empty run still becomes a block
        when the two states differ, to reorder or drop values. Constants are left out of the runs
        and emitted by the blocks that read them (``block``). The parts are combined in order into
        a balanced ``seq`` tree (``_sequence``)."""
        segments: list = [[]]
        for item in items:
            if isinstance(item, int):
                if self.nodes[item]["kind"] != "const":
                    segments[-1].append(item)
            else:
                segments += [item, []]
        passing, leaving, after = {}, {}, self.kept(exit)
        for k in reversed(range(len(segments))):
            if isinstance(segments[k], list):
                after = self.live(segments[k], list(after))
            else:
                passing[k] = self.through(segments[k], after)
                leaving[k] = passing[k] if isinstance(segments[k], Loop) else \
                    sorted(after - set(segments[k].outs))
                after = self.kept(self.head(segments[k])) | set(passing[k])
        parts, state = [], list(entry)
        for k, segment in enumerate(segments):
            if isinstance(segment, list):
                target = exit if k + 1 == len(segments) else \
                    self.head(segments[k + 1]) + passing[k + 1]
                if segment or state != target:
                    parts.append(self.block(segment, state, target))
                state = target
            else:
                parts.append(self.flow(segment, passing[k], leaving[k]))
                state = segment.outs + leaving[k]
        return _sequence(parts)

    def flow(self, flow: Loop | Cond, passing: list[int], leaving: list[int]) -> list:
        if isinstance(flow, Cond):
            return ["cond", *[self.region(branch, passing, results + leaving)
                              for branch, results in zip(flow.branches, flow.results)]]
        frame, exit = flow.slots + passing, flow.results + passing
        if flow.test is None:
            return ["scan", flow.length, self.region(flow.body, frame, exit)]
        return ["while", self.region(flow.test, frame, [flow.holds]),
                self.region(flow.body, frame, exit)]

    def block(self, run: list[int], entry: list[int], exit: list[int]) -> list:
        """The basic block of the nodes ``run``, from the state ``entry`` to the state ``exit``.

        The block has one input per value of ``entry``, then the nodes of ``run``, renumbered.
        Each constant that a node or ``exit`` reads is copied into the block just before its first
        reader. A non-constant value that is neither in ``entry`` nor in ``run`` raises
        ``NotImplementedError``."""
        local: list[dict[str, Any]] = []
        number: dict[int, int] = {}
        for j in entry:
            number.setdefault(j, len(local))
            local.append(dict(id=len(local), kind="input", parents=[],
                              shape=self.nodes[j]["shape"], dtype=self.nodes[j]["dtype"]))

        def read(j: int) -> int:
            if j not in number:
                if self.nodes[j]["kind"] != "const":
                    raise NotImplementedError(f"IR import: node {j} is not in a block's state")
                number[j] = len(local)
                local.append(dict(self.nodes[j], id=len(local)))
            return number[j]

        for i in run:
            parents = [read(j) for j in self.nodes[i].get("parents", [])]
            number[i] = len(local)
            local.append(dict(self.nodes[i], id=len(local), parents=parents))
        outputs = [read(j) for j in exit]
        artifact, refs, _ = _artifact.lower(local, list(range(len(entry))), outputs, self.table)
        for j, k in number.items():
            self.where.setdefault(j, (self.blocks, refs[k]))
        self.blocks += 1
        return ["block", artifact]


def entry(shape: list[int], element: str, code: int | None = None) -> list[dict[str, Any]]:
    """The record fields of a registered operator that indexes the leading axis of a tensor of
    shape ``shape`` and element ``element`` at a runtime int64 scalar ``i``.

    Without ``code``, these are the fields of the ``Op.gather`` that reads row ``i``, the slice
    at index ``i`` of the leading axis. With the scatter rule ``code``, they are the fields of the
    ``Op.scatter`` that writes a value into row ``i``. Both importers lower a scan with them
    (PyTorch's ``map`` and JAX's ``scan``): each iteration gathers its rows of the scanned
    operands and scatters its rows of the stacked outputs."""
    fields = [{"shape": list(shape)}, {"shape": []}]
    if code is None:
        return fields + [{"nats": [0]}, {"pairs": []}, {"element": element}]
    return fields + [{"nat": code}, {"nats": [0]}, {"element": element}]

def _sequence(parts: list) -> list:
    """The flow that runs ``parts`` in sequence, or ``["skip"]`` if there are none.

    The parts are combined as a balanced binary tree of ``seq`` nodes. ``Flow.eval`` runs
    ``seq first second`` as ``first`` followed by ``second`` on its result, so any bracketing
    runs the parts in order, and ``Flow.blocks`` lists their blocks in order.
    The balanced tree has depth about log2 of the number of parts. A right-nested chain would
    have depth linear in it, and a long region, such as an unrolled scan of a cond, would exceed
    Python's recursion limit in ``json`` and ``copy``."""
    if not parts:
        return ["skip"]
    if len(parts) == 1:
        return parts[0]
    half = len(parts) // 2
    return ["seq", _sequence(parts[:half]), _sequence(parts[half:])]


def lower(nodes: list, input_ids: list[int], output_ids: list[int], region: list, table: dict,
          fuel: int) -> tuple[dict, dict[int, tuple[int, list[int]]]]:
    """Lower the top-level region ``region`` of the internal nodes ``nodes`` to a flow artifact.

    The program runs from the inputs ``input_ids`` to the outputs ``output_ids``, and its blocks
    are written under the op table ``table``. Each while loop runs at most ``fuel`` iterations
    each time it is entered. The region is pruned first (``prune``). Returns the artifact and,
    for each value that some block holds, the first such block (numbered in the order of Lean's
    ``Flow.blocks``) and the value's ``[step, output]`` reference in it."""
    lowering = _Lowering(nodes, table)
    flow = lowering.region(prune(nodes, region, output_ids), list(input_ids), list(output_ids))
    artifact = {"format": table["format"], "version": table["flow_version"], "fuel": fuel,
                "flow": flow}
    return artifact, lowering.where
