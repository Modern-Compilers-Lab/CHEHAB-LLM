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

export function countOperations(input: string): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const { text, kind } of highlight(input)) {
    if (kind === "vec-op" || kind === "arith-op") {
      counts[text] = (counts[text] ?? 0) + 1;
    }
  }
  return counts;
}
