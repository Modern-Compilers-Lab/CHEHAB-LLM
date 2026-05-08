export type SExpr = string | SExpr[];

export function tokenize(input: string): string[] {
  const tokens: string[] = [];
  let i = 0;
  while (i < input.length) {
    const c = input[i];
    if (c === "(" || c === ")") {
      tokens.push(c);
      i++;
    } else if (/\s/.test(c)) {
      i++;
    } else {
      let j = i;
      while (j < input.length && !/\s|\(|\)/.test(input[j])) j++;
      tokens.push(input.slice(i, j));
      i = j;
    }
  }
  return tokens;
}

export function parse(input: string): SExpr {
  const tokens = tokenize(input);
  let idx = 0;
  function read(): SExpr {
    if (idx >= tokens.length) throw new Error("Unexpected end of input");
    const t = tokens[idx++];
    if (t === "(") {
      const list: SExpr[] = [];
      while (idx < tokens.length && tokens[idx] !== ")") {
        list.push(read());
      }
      if (tokens[idx] !== ")") throw new Error("Missing closing paren");
      idx++;
      return list;
    }
    if (t === ")") throw new Error("Unexpected )");
    return t;
  }
  return read();
}

const VEC_OPS = new Set([
  "Vec",
  "VecAdd",
  "VecMul",
  "VecMinus",
  "VecRotate",
  "VecAddRot",
  "VecMulRot",
  "VecNeg",
]);
const ARITH_OPS = new Set(["+", "-", "*", "/"]);

export type TokenKind =
  | "paren"
  | "vec-op"
  | "arith-op"
  | "number"
  | "variable"
  | "whitespace";

export interface HighlightedToken {
  text: string;
  kind: TokenKind;
}

export function highlight(input: string): HighlightedToken[] {
  const result: HighlightedToken[] = [];
  let i = 0;
  while (i < input.length) {
    const c = input[i];
    if (c === "(" || c === ")") {
      result.push({ text: c, kind: "paren" });
      i++;
    } else if (/\s/.test(c)) {
      let j = i;
      while (j < input.length && /\s/.test(input[j])) j++;
      result.push({ text: input.slice(i, j), kind: "whitespace" });
      i = j;
    } else {
      let j = i;
      while (j < input.length && !/\s|\(|\)/.test(input[j])) j++;
      const word = input.slice(i, j);
      let kind: TokenKind = "variable";
      if (VEC_OPS.has(word)) kind = "vec-op";
      else if (ARITH_OPS.has(word)) kind = "arith-op";
      else if (/^-?\d+(\.\d+)?$/.test(word)) kind = "number";
      result.push({ text: word, kind });
      i = j;
    }
  }
  return result;
}

function flatString(node: SExpr): string {
  if (typeof node === "string") return node;
  return "(" + node.map(flatString).join(" ") + ")";
}

function formatNode(
  node: SExpr,
  col: number,
  maxWidth: number,
  indentStep: number,
): string {
  if (typeof node === "string") return node;
  const flat = flatString(node);
  if (col + flat.length <= maxWidth) return flat;
  if (node.length === 0) return "()";

  // Keep leading atoms glued to the head (operator + ID tokens), only break
  // out list children onto indented lines. Produces:
  //   (VecAdd <ID:26>
  //     (Vec <ID:27> ...)
  //     (Vec <ID:34> ...))
  const indent = " ".repeat(col + indentStep);
  const tail: string[] = [];
  let head = "(";
  let inHead = true;
  for (let i = 0; i < node.length; i++) {
    const child = node[i]!;
    if (inHead && typeof child === "string") {
      head += (i > 0 ? " " : "") + child;
    } else {
      inHead = false;
      tail.push(indent + formatNode(child, col + indentStep, maxWidth, indentStep));
    }
  }
  if (tail.length === 0) return head + ")";
  return head + "\n" + tail.join("\n") + ")";
}

/** Pretty-print a VecLang s-expression. Forms that fit within `maxWidth`
 * stay on one line; deeper nests break onto indented lines. Round-trip
 * with `parse(prettyPrint(s)) === parse(s)` (whitespace-insensitive). */
export function prettyPrint(input: string, maxWidth = 80, indentStep = 2): string {
  try {
    const tree = parse(input);
    return formatNode(tree, 0, maxWidth, indentStep);
  } catch {
    // Malformed input: fall back to the original string so we never blow up
    // a render over a bad expression.
    return input;
  }
}

/** One-line head summary, e.g. `(VecAdd <ID:26> …)`. Used when a card is
 * collapsed to keep vertical space tiny while still hinting at the form. */
export function summarize(input: string): string {
  try {
    const tree = parse(input);
    if (typeof tree === "string") return tree;
    if (tree.length === 0) return "()";
    const atoms: string[] = [];
    let truncated = false;
    for (const child of tree) {
      if (typeof child === "string") {
        atoms.push(child);
      } else {
        truncated = true;
        break;
      }
    }
    return "(" + atoms.join(" ") + (truncated ? " …" : "") + ")";
  } catch {
    return input.slice(0, 60) + (input.length > 60 ? "…" : "");
  }
}

export function countOperations(input: string): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const { text, kind } of highlight(input)) {
    if (kind === "vec-op" || kind === "arith-op") {
      counts[text] = (counts[text] ?? 0) + 1;
    }
  }
  return counts;
}
