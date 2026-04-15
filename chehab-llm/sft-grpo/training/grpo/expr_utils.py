from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

ID_TOKEN_RE = re.compile(r"^<ID:(\d+)>$")


@dataclass(frozen=True)
class CostWeights:
    op_scalar: float = 1.0
    op_vector: float = 0.25
    op_other: float = 1.0
    rotation: float = 1.0
    depth: float = 0.1
    mul_depth: float = 0.2


@dataclass(frozen=True)
class ExprNode:
    op: str
    node_id: Optional[int]
    children: Tuple["ExprNode", ...]


@dataclass(frozen=True)
class RewriteState:
    expression: str
    root: ExprNode
    id_to_path: Dict[int, Tuple[int, ...]]


@dataclass(frozen=True)
class RewriteAction:
    rule: str
    target_id: int
    direction: str = "forward"


def _parse_int_token(token: str) -> Optional[int]:
    try:
        if token.startswith("+"):
            token = token[1:]
        return int(token)
    except (ValueError, TypeError):
        return None


def _tokenize(expr: str) -> List[str]:
    return expr.replace("(", " ( ").replace(")", " ) ").split()


def _parse_tokens(tokens: List[str]) -> ExprNode:
    token = tokens.pop(0)
    if token != "(":
        return ExprNode(op=token, node_id=None, children=())

    if not tokens:
        raise ValueError("Unexpected end of tokens after '('")

    op = tokens.pop(0)
    node_id = None
    if tokens:
        match = ID_TOKEN_RE.match(tokens[0])
        if match:
            node_id = int(match.group(1))
            tokens.pop(0)

    children: List[ExprNode] = []
    while tokens:
        if tokens[0] == ")":
            tokens.pop(0)
            break
        if tokens[0] == "(":
            child = _parse_tokens(tokens)
        else:
            child = ExprNode(op=tokens.pop(0), node_id=None, children=())
        children.append(child)

    return ExprNode(op=op, node_id=node_id, children=tuple(children))


@lru_cache(maxsize=512)
def _parse_expression_with_ids(expr: str) -> Tuple[ExprNode, Dict[int, Tuple[int, ...]]]:
    tokens = _tokenize(expr)
    if not tokens:
        raise ValueError("Empty expression")
    root = _parse_tokens(tokens)
    if tokens:
        raise ValueError("Unexpected trailing tokens after parse")

    id_to_path: Dict[int, Tuple[int, ...]] = {}

    def walk(node: ExprNode, path: Tuple[int, ...]) -> None:
        if node.node_id is not None:
            id_to_path[node.node_id] = path
        for idx, child in enumerate(node.children):
            walk(child, path + (idx,))

    walk(root, ())
    return root, id_to_path


def _node_at_path(root: ExprNode, path: Sequence[int]) -> Optional[ExprNode]:
    node = root
    for idx in path:
        if not node.children or idx >= len(node.children):
            return None
        node = node.children[idx]
    return node


def _collect_ids(node: ExprNode, ids: set) -> None:
    if node.node_id is not None:
        ids.add(node.node_id)
    for child in node.children:
        _collect_ids(child, ids)


def _serialize_with_ids(node: ExprNode, alloc) -> str:
    node_id = node.node_id if node.node_id is not None else alloc()
    if not node.children:
        return f"({node.op} <ID:{node_id}>)"
    rendered = " ".join(_serialize_with_ids(child, alloc) for child in node.children)
    return f"({node.op} <ID:{node_id}> {rendered})"


def _is_const_value(node: ExprNode, value: int) -> bool:
    if node.children:
        return False
    token_val = _parse_int_token(node.op)
    return token_val == value


def _has_non_identity(nodes: Sequence[ExprNode], identity: int) -> bool:
    for node in nodes:
        if not _is_const_value(node, identity):
            return True
    return False


def _is_composed(node: ExprNode) -> bool:
    return bool(node.children)


def _apply_vectorize(node: ExprNode, scalar_op: str, vector_op: str, unary: bool) -> Optional[ExprNode]:
    if node.op != "Vec":
        return None
    lanes = node.children
    if not lanes:
        return None

    if unary:
        if not all(lane.op == scalar_op and len(lane.children) == 1 for lane in lanes):
            return None
        operands = [lane.children[0] for lane in lanes]
        operand_vec = ExprNode(op="Vec", node_id=None, children=tuple(operands))
        return ExprNode(op=vector_op, node_id=None, children=(operand_vec,))

    if not all(lane.op == scalar_op and len(lane.children) == 2 for lane in lanes):
        return None

    lefts = [lane.children[0] for lane in lanes]
    rights = [lane.children[1] for lane in lanes]

    if scalar_op in {"+", "-"}:
        if not _has_non_identity(lefts + rights, 0):
            return None
    elif scalar_op == "*":
        if not _has_non_identity(lefts + rights, 1):
            return None

    left_vec = ExprNode(op="Vec", node_id=None, children=tuple(lefts))
    right_vec = ExprNode(op="Vec", node_id=None, children=tuple(rights))
    return ExprNode(op=vector_op, node_id=None, children=(left_vec, right_vec))


def _apply_rotation_vectorize(node: ExprNode, scalar_op: str, vector_op: str) -> Optional[ExprNode]:
    if node.op != "Vec":
        return None
    lanes = node.children
    if not lanes:
        return None

    first_lane = lanes[0]
    if first_lane.op != scalar_op:
        return None

    is_binary = len(first_lane.children) == 2
    if not is_binary:
        return None

    if not all(lane.op == scalar_op and len(lane.children) == 2 for lane in lanes):
        return None
    lefts = [lane.children[0] for lane in lanes]
    rights = [lane.children[1] for lane in lanes]
    if not all(_is_composed(child) for child in lefts + rights):
        return None
    doubled = lefts + rights

    doubled_vec = ExprNode(op="Vec", node_id=None, children=tuple(doubled))
    shift = ExprNode(op=str(len(lanes)), node_id=None, children=())
    return ExprNode(op=vector_op, node_id=None, children=(doubled_vec, shift))


def _apply_constant_fold(node: ExprNode) -> Optional[ExprNode]:
    if not node.children:
        if _parse_int_token(node.op) is not None:
            return node
        return None
    if node.op not in {"+", "*", "-"}:
        return None

    values: List[int] = []
    for child in node.children:
        if child.children:
            return None
        val = _parse_int_token(child.op)
        if val is None:
            return None
        values.append(val)

    if node.op == "+" and len(values) == 2:
        result = values[0] + values[1]
    elif node.op == "*" and len(values) == 2:
        result = values[0] * values[1]
    elif node.op == "-" and len(values) == 1:
        result = -values[0]
    elif node.op == "-" and len(values) == 2:
        result = values[0] - values[1]
    else:
        return None

    return ExprNode(op=str(result), node_id=None, children=())


def _apply_constant_unfold(node: ExprNode) -> Optional[ExprNode]:
    if node.children:
        return None
    value = _parse_int_token(node.op)
    if value is None:
        return None

    zero = ExprNode(op="0", node_id=None, children=())
    if value == 0:
        # Mirror common trace behavior: 0 -> (* 0 0).
        return ExprNode(op="*", node_id=None, children=(zero, zero))

    const = ExprNode(op=str(value), node_id=None, children=())
    if value == 1:
        # Preserve 1 while staying foldable.
        return ExprNode(op="-", node_id=None, children=(const, zero))

    return ExprNode(op="+", node_id=None, children=(const, zero))


def _apply_identity_rule(node: ExprNode, rule_name: str) -> Optional[ExprNode]:
    zero = ExprNode(op="0", node_id=None, children=())
    one = ExprNode(op="1", node_id=None, children=())

    if rule_name == "add-0-0+0" and _is_const_value(node, 0):
        return ExprNode(op="+", node_id=None, children=(zero, zero))
    if rule_name == "neg-0-0+0" and _is_const_value(node, 0):
        return ExprNode(op="-", node_id=None, children=(zero,))
    if rule_name == "sub-0-0-0" and _is_const_value(node, 0):
        return ExprNode(op="-", node_id=None, children=(zero, zero))
    if rule_name == "mul-0-0*0" and _is_const_value(node, 0):
        return ExprNode(op="*", node_id=None, children=(zero, zero))

    if rule_name == "add-a-a+0":
        return ExprNode(op="+", node_id=None, children=(node, zero))
    if rule_name == "mul-a-a*1":
        return ExprNode(op="*", node_id=None, children=(node, one))
    if rule_name == "sub-a-a-0":
        return ExprNode(op="-", node_id=None, children=(node, zero))

    if rule_name == "add-a*b-0+a*b" and node.op == "*" and len(node.children) == 2:
        return ExprNode(op="+", node_id=None, children=(zero, node))
    if rule_name == "add-a-b-0+a-b" and node.op == "-" and len(node.children) == 2:
        return ExprNode(op="+", node_id=None, children=(zero, node))
    if rule_name == "add--a-0+-a" and node.op == "-" and len(node.children) == 1:
        return ExprNode(op="+", node_id=None, children=(zero, node))

    if rule_name == "mul-a+b-1-a+b" and node.op == "+" and len(node.children) == 2:
        return ExprNode(op="*", node_id=None, children=(one, node))
    if rule_name == "mul-a-b-1-a-b" and node.op == "-" and len(node.children) == 2:
        return ExprNode(op="*", node_id=None, children=(one, node))

    return None


def _normalize_rule_name(rule_name: Optional[str]) -> Optional[str]:
    if not rule_name:
        return None
    name = rule_name
    vectorize_prefixes = (
        "add-vectorize",
        "mul-vectorize",
        "sub-vectorize",
        "neg-vectorize",
        "rot-add-vectorize",
        "rot-mul-vectorize",
        "rot-min-vectorize",
        "rot-sub-vectorize",
    )
    for prefix in vectorize_prefixes:
        if name.startswith(prefix + "-") and name[len(prefix) + 1 :].isdigit():
            name = prefix
            break
    if name.startswith("rot-min-vectorize"):
        name = name.replace("rot-min-vectorize", "rot-sub-vectorize")
    return name


_RULE_APPLIERS = {
    "constant-fold": _apply_constant_fold,
    "add-vectorize": lambda node: _apply_vectorize(node, "+", "VecAdd", unary=False),
    "mul-vectorize": lambda node: _apply_vectorize(node, "*", "VecMul", unary=False),
    "sub-vectorize": lambda node: _apply_vectorize(node, "-", "VecMinus", unary=False),
    "neg-vectorize": lambda node: _apply_vectorize(node, "-", "VecNeg", unary=True),
    "rot-add-vectorize": lambda node: _apply_rotation_vectorize(node, "+", "VecAddRot"),
    "rot-mul-vectorize": lambda node: _apply_rotation_vectorize(node, "*", "VecMulRot"),
    "rot-sub-vectorize": lambda node: _apply_rotation_vectorize(node, "-", "VecMinusRot"),
}

_IDENTITY_RULES = {
    "add-0-0+0",
    "add-a-a+0",
    "add-a*b-0+a*b",
    "add-a-b-0+a-b",
    "add--a-0+-a",
    "neg-0-0+0",
    "sub-0-0-0",
    "sub-a-a-0",
    "mul-0-0*0",
    "mul-a-a*1",
    "mul-a+b-1-a+b",
    "mul-a-b-1-a-b",
}

# Identity-style "expansion" rules that apply on almost any node and are rarely useful
# under a tight context budget.
#
# 2026-04-15: expanded from 3 to 8 after the 71-benchmark constrained-nocod eval showed
# that 5 pattern-matched identity rules (previously classified "conditional" and thus
# not filtered) dominated 91% of 1137 applied rewrites, all in cost-adding direction.
# We keep the rarer literal-zero identity expansions (add-0-0+0, neg-0-0+0, sub-0-0-0,
# mul-0-0*0) in the action list — they fire on fewer nodes and don't dominate.
_UNCONDITIONAL_IDENTITY_RULES = {
    # universal: apply anywhere
    "add-a-a+0",
    "mul-a-a*1",
    "sub-a-a-0",
    # high-firing pattern expansions that dominated the eval (91% of bad rewrites)
    "add-a*b-0+a*b",
    "mul-a+b-1-a+b",
    "add-a-b-0+a-b",
    "mul-a-b-1-a-b",
    "add--a-0+-a",
}


def _apply_rule_on_node(node: ExprNode, rule_name: str) -> Optional[ExprNode]:
    rule = _normalize_rule_name(rule_name)
    if rule is None:
        return None

    applier = _RULE_APPLIERS.get(rule)
    if applier is not None:
        return applier(node)
    if rule in _IDENTITY_RULES:
        return _apply_identity_rule(node, rule)
    return None


def _apply_rule_on_node_backward(node: ExprNode, rule_name: str) -> Optional[ExprNode]:
    rule = _normalize_rule_name(rule_name)
    if rule is None:
        return None
    if rule == "constant-fold":
        return _apply_constant_unfold(node)
    return None


def _apply_rule_at_path(
    node: ExprNode,
    path: Sequence[int],
    rule_name: str,
) -> Tuple[ExprNode, bool]:
    if not path:
        updated = _apply_rule_on_node(node, rule_name)
        if updated is None:
            return node, False
        return updated, True

    if not node.children:
        return node, False

    index = path[0]
    if index >= len(node.children):
        return node, False

    child = node.children[index]
    new_child, applied = _apply_rule_at_path(child, path[1:], rule_name)
    if not applied:
        return node, False

    new_children = list(node.children)
    new_children[index] = new_child
    return ExprNode(op=node.op, node_id=node.node_id, children=tuple(new_children)), True


def _apply_rule_at_path_backward(
    node: ExprNode,
    path: Sequence[int],
    rule_name: str,
) -> Tuple[ExprNode, bool]:
    if not path:
        updated = _apply_rule_on_node_backward(node, rule_name)
        if updated is None:
            return node, False
        return updated, True

    if not node.children:
        return node, False

    index = path[0]
    if index >= len(node.children):
        return node, False

    child = node.children[index]
    new_child, applied = _apply_rule_at_path_backward(child, path[1:], rule_name)
    if not applied:
        return node, False

    new_children = list(node.children)
    new_children[index] = new_child
    return ExprNode(op=node.op, node_id=node.node_id, children=tuple(new_children)), True


SCALAR_OPS = {"+", "-", "*"}
VECTOR_OPS = {"VecAdd", "VecMinus", "VecMul", "VecNeg", "VecAddRot", "VecMinusRot", "VecMulRot"}
MUL_OPS = {"*", "VecMul", "VecMulRot"}


def _operation_cost(node: ExprNode, weights: CostWeights) -> float:
    if not node.children:
        return 0.0

    if node.op == "Vec":
        base = 0.0
    elif node.op in SCALAR_OPS:
        base = weights.op_scalar
    elif node.op in VECTOR_OPS:
        base = weights.op_vector
    else:
        base = weights.op_other

    return base + sum(_operation_cost(child, weights) for child in node.children)


def _rotation_count(node: ExprNode) -> float:
    count = 0.0
    if node.op in {"VecAddRot", "VecMinusRot", "VecMulRot"} and len(node.children) >= 2:
        shift_node = node.children[1]
        if not shift_node.children:
            shift = _parse_int_token(shift_node.op)
            if shift is not None:
                count += abs(float(shift))
    for child in node.children:
        count += _rotation_count(child)
    return count


def _tree_depth(node: ExprNode) -> int:
    if not node.children:
        return 1
    return 1 + max(_tree_depth(child) for child in node.children)


def _mul_depth(node: ExprNode) -> int:
    if not node.children:
        return 0
    child_depth = max(_mul_depth(child) for child in node.children)
    if node.op in MUL_OPS:
        return 1 + child_depth
    return child_depth


def _compute_cost(node: ExprNode, weights: CostWeights) -> float:
    op_cost = _operation_cost(node, weights)
    rot_cost = weights.rotation * _rotation_count(node)
    depth_cost = weights.depth * _tree_depth(node)
    mul_depth_cost = weights.mul_depth * _mul_depth(node)
    return op_cost + rot_cost + depth_cost + mul_depth_cost


def parse_state(expression: Optional[str]) -> Optional[RewriteState]:
    if not expression:
        return None
    try:
        root, id_to_path = _parse_expression_with_ids(expression)
    except Exception:
        return None
    return RewriteState(expression=expression, root=root, id_to_path=id_to_path)


def apply_action(state: RewriteState, action: RewriteAction) -> Tuple[Optional[ExprNode], bool]:
    path = state.id_to_path.get(action.target_id)
    if path is None:
        return None, False
    if action.direction == "backward":
        new_root, applied = _apply_rule_at_path_backward(state.root, list(path), action.rule)
    else:
        new_root, applied = _apply_rule_at_path(state.root, list(path), action.rule)
    if not applied:
        return None, False
    return new_root, True


def compute_cost(node: ExprNode, weights: CostWeights) -> float:
    return _compute_cost(node, weights)


def state_from_root(root: ExprNode, *, expression: Optional[str] = None) -> RewriteState:
    id_to_path: Dict[int, Tuple[int, ...]] = {}

    def walk(node: ExprNode, path: Tuple[int, ...]) -> None:
        if node.node_id is not None:
            id_to_path[node.node_id] = path
        for idx, child in enumerate(node.children):
            walk(child, path + (idx,))

    walk(root, ())
    return RewriteState(expression=expression or "", root=root, id_to_path=id_to_path)


def expression_from_root(root: ExprNode) -> str:
    ids = set()
    _collect_ids(root, ids)
    next_id = (max(ids) + 1) if ids else 0

    def alloc() -> int:
        nonlocal next_id
        value = next_id
        next_id += 1
        return value

    return _serialize_with_ids(root, alloc)


def _vectorize_prefixes() -> List[str]:
    return sorted(name for name in _RULE_APPLIERS if "vectorize" in name)


def _non_vectorize_rules() -> List[str]:
    return sorted(name for name in _RULE_APPLIERS if "vectorize" not in name)


def _display_prefix(prefix: str) -> str:
    if prefix == "rot-sub-vectorize":
        return "rot-min-vectorize"
    return prefix


def list_applicable_actions_for_state(state: RewriteState) -> List[Dict[str, object]]:
    actions: List[Dict[str, object]] = []
    seen: set[Tuple[str, int, str]] = set()

    def _add(rule: str, target_id: int, direction: str) -> None:
        key = (rule, target_id, direction)
        if key in seen:
            return
        seen.add(key)
        actions.append({"rule": rule, "target_id": target_id, "direction": direction})

    base_rules = sorted(_IDENTITY_RULES) + _non_vectorize_rules()
    for target_id in sorted(state.id_to_path):
        for rule in base_rules:
            action = RewriteAction(rule=rule, target_id=target_id, direction="forward")
            new_root, applied = apply_action(state, action)
            if applied and new_root is not None:
                _add(rule, target_id, "forward")

        # Backward-only rules (currently constant-fold).
        for rule in ("constant-fold",):
            action = RewriteAction(rule=rule, target_id=target_id, direction="backward")
            new_root, applied = apply_action(state, action)
            if applied and new_root is not None:
                _add(rule, target_id, "backward")

    vectorize_prefixes = _vectorize_prefixes()
    for target_id in sorted(state.id_to_path):
        path = state.id_to_path[target_id]
        node = _node_at_path(state.root, path)
        if node is None or node.op != "Vec":
            continue
        lanes = node.children
        if not lanes:
            continue
        n = len(lanes)
        for prefix in vectorize_prefixes:
            display_rule = f"{_display_prefix(prefix)}-{n}"
            action = RewriteAction(rule=display_rule, target_id=target_id, direction="forward")
            new_root, applied = apply_action(state, action)
            if applied and new_root is not None:
                _add(display_rule, target_id, "forward")

    actions.sort(key=lambda item: (int(item["target_id"]), str(item["direction"]), str(item["rule"])))
    return actions


def list_applicable_actions_for_state_limited(
    state: RewriteState,
    *,
    max_actions: Optional[int] = None,
    seed: Optional[int] = None,
    shuffle: bool = False,
    include_unconditional_identities: bool = True,
) -> List[Dict[str, object]]:
    """List actions for a state while optionally capping enumeration.

    This is meant to keep indexed prompts within context limits on very large programs/circuits.

    - When max_actions is set, enumeration short-circuits after enough applicable actions are found.
    - Vectorization actions (including rot-*) are enumerated first because they are typically
      high-impact and sparse compared to identity/expansion actions.

    The returned list is always sorted to give stable indexing for "Action: <k>" prompts.
    """

    actions: List[Dict[str, object]] = []
    seen: set[Tuple[str, int, str]] = set()

    def _add(rule: str, target_id: int, direction: str) -> None:
        key = (rule, target_id, direction)
        if key in seen:
            return
        seen.add(key)
        actions.append({"rule": rule, "target_id": target_id, "direction": direction})

    identity_rules_sorted = sorted(_IDENTITY_RULES)
    unconditional = [r for r in identity_rules_sorted if r in _UNCONDITIONAL_IDENTITY_RULES]
    conditional = [r for r in identity_rules_sorted if r not in _UNCONDITIONAL_IDENTITY_RULES]

    # In capped mode, identity-expansion rules are extremely numerous. Enumerate non-vectorize
    # appliers first, then conditional identities, then (optionally) unconditional expansions.
    base_rules: List[str] = _non_vectorize_rules() + list(conditional)
    if include_unconditional_identities:
        base_rules += unconditional

    target_ids = list(state.id_to_path.keys())
    target_ids.sort()
    if shuffle:
        rng = random.Random(0 if seed is None else int(seed))
        rng.shuffle(target_ids)
        rng.shuffle(base_rules)

    budget: Optional[int] = None
    if isinstance(max_actions, int) and max_actions > 0:
        budget = int(max_actions)

    vectorize_prefixes = _vectorize_prefixes()

    # Phase 1: add vectorization candidates first.
    for target_id in target_ids:
        if budget is not None and len(actions) >= budget:
            break
        path = state.id_to_path.get(target_id)
        if path is None:
            continue
        node = _node_at_path(state.root, path)
        if node is None or node.op != "Vec":
            continue
        lanes = node.children
        if not lanes:
            continue
        n = len(lanes)
        for prefix in vectorize_prefixes:
            if budget is not None and len(actions) >= budget:
                break
            display_rule = f"{_display_prefix(prefix)}-{n}"
            action = RewriteAction(rule=display_rule, target_id=target_id, direction="forward")
            new_root, applied = apply_action(state, action)
            if applied and new_root is not None:
                _add(display_rule, target_id, "forward")

    # Phase 2: fill with other applicable actions.
    for target_id in target_ids:
        if budget is not None and len(actions) >= budget:
            break

        for rule in base_rules:
            if budget is not None and len(actions) >= budget:
                break
            action = RewriteAction(rule=rule, target_id=target_id, direction="forward")
            new_root, applied = apply_action(state, action)
            if applied and new_root is not None:
                _add(rule, target_id, "forward")

        if budget is not None and len(actions) >= budget:
            break

        for rule in ("constant-fold",):
            if budget is not None and len(actions) >= budget:
                break
            action = RewriteAction(rule=rule, target_id=target_id, direction="backward")
            new_root, applied = apply_action(state, action)
            if applied and new_root is not None:
                _add(rule, target_id, "backward")

    actions.sort(key=lambda item: (int(item["target_id"]), str(item["direction"]), str(item["rule"])))
    if budget is not None:
        return actions[:budget]
    return actions


def list_applicable_actions(expression: Optional[str]) -> List[Dict[str, object]]:
    if not expression:
        return []
    state = parse_state(expression)
    if state is None:
        return []
    return list_applicable_actions_for_state(state)


def list_applicable_actions_limited(
    expression: Optional[str],
    *,
    max_actions: Optional[int] = None,
    seed: Optional[int] = None,
    shuffle: bool = False,
    include_unconditional_identities: bool = True,
) -> List[Dict[str, object]]:
    if not expression:
        return []
    state = parse_state(expression)
    if state is None:
        return []
    return list_applicable_actions_for_state_limited(
        state,
        max_actions=max_actions,
        seed=seed,
        shuffle=shuffle,
        include_unconditional_identities=include_unconditional_identities,
    )


def format_available_actions(expression: Optional[str], *, indent: int = 2) -> str:
    actions = list_applicable_actions(expression)
    return json.dumps(actions, indent=indent)


def format_available_actions_for_state(state: RewriteState, *, indent: int = 2) -> str:
    actions = list_applicable_actions_for_state(state)
    return json.dumps(actions, indent=indent)


def _format_action_lines(actions: List[Dict[str, object]]) -> str:
    if not actions:
        return "(none)"
    lines = []
    for idx, action in enumerate(actions, start=1):
        rule = action.get("rule")
        target_id = action.get("target_id")
        direction = action.get("direction", "forward")
        lines.append(f"{idx}. rule=`{rule}`, target_id=`{target_id}`, direction=`{direction}`")
    return "\n".join(lines)


def format_available_actions_block(expression: Optional[str], *, indent: int = 2) -> str:
    actions = list_applicable_actions(expression)
    return _format_action_lines(actions)


def format_available_actions_block_for_state(state: RewriteState, *, indent: int = 2) -> str:
    actions = list_applicable_actions_for_state(state)
    return _format_action_lines(actions)


def _render_subtree(
    node: ExprNode,
    *,
    max_depth: int,
    max_nodes: int,
) -> str:
    used = 0

    def rec(cur: ExprNode, depth: int) -> str:
        nonlocal used
        if used >= max_nodes:
            return "..."
        used += 1
        id_part = f" <ID:{cur.node_id}>" if cur.node_id is not None else ""
        if not cur.children:
            if cur.node_id is not None:
                return f"({cur.op}{id_part})"
            return str(cur.op)
        if depth <= 0:
            return f"({cur.op}{id_part} ...)"
        rendered_children = " ".join(rec(child, depth - 1) for child in cur.children)
        return f"({cur.op}{id_part} {rendered_children})"

    return rec(node, max_depth)


def format_available_actions_block_from_actions(
    actions: Sequence[Dict[str, Any]],
    *,
    state: Optional[RewriteState] = None,
    include_target_preview: bool = False,
    target_preview_depth: int = 2,
    target_preview_max_nodes: int = 64,
) -> str:
    if not actions:
        return "(none)"
    lines: List[str] = []
    for idx, action in enumerate(actions, start=1):
        rule = action.get("rule")
        target_id = action.get("target_id")
        direction = action.get("direction", "forward")
        line = f"{idx}. rule=`{rule}`, target_id=`{target_id}`, direction=`{direction}`"
        if include_target_preview and state is not None:
            try:
                target_id_int = int(target_id)  # type: ignore[arg-type]
            except Exception:
                target_id_int = None
            if target_id_int is not None and target_id_int in state.id_to_path:
                node = _node_at_path(state.root, state.id_to_path[target_id_int])
                if node is not None:
                    preview = _render_subtree(
                        node,
                        max_depth=max(0, int(target_preview_depth)),
                        max_nodes=max(1, int(target_preview_max_nodes)),
                    )
                    line = f"{line}\n   target: {preview}"
        lines.append(line)
    return "\n".join(lines)


__all__ = [
    "CostWeights",
    "ExprNode",
    "RewriteAction",
    "RewriteState",
    "apply_action",
    "compute_cost",
    "expression_from_root",
    "format_available_actions",
    "format_available_actions_for_state",
    "format_available_actions_block",
    "format_available_actions_block_for_state",
    "format_available_actions_block_from_actions",
    "list_applicable_actions",
    "list_applicable_actions_for_state",
    "list_applicable_actions_limited",
    "list_applicable_actions_for_state_limited",
    "parse_state",
    "state_from_root",
]
