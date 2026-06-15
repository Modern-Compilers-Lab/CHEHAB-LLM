import { describe, it, expect } from "vitest";
import {
  tokenize,
  parse,
  highlight,
  prettyPrint,
  summarize,
  countOperations,
} from "@/lib/veclang";

describe("tokenize", () => {
  it("splits parens, operators, and atoms", () => {
    expect(tokenize("(+ a b)")).toEqual(["(", "+", "a", "b", ")"]);
  });
  it("ignores whitespace runs", () => {
    expect(tokenize("(  Vec   x )")).toEqual(["(", "Vec", "x", ")"]);
  });
});

describe("parse", () => {
  it("builds a nested s-expression tree", () => {
    expect(parse("(+ a (* b c))")).toEqual(["+", "a", ["*", "b", "c"]]);
  });
  it("returns a bare atom unchanged", () => {
    expect(parse("x")).toBe("x");
  });
  it("throws on a missing closing paren", () => {
    expect(() => parse("(+ a b")).toThrow();
  });
  it("throws on an unexpected closing paren", () => {
    expect(() => parse(")")).toThrow();
  });
});

describe("highlight", () => {
  it("classifies vec-ops, arith-ops, numbers, and variables", () => {
    const kinds = Object.fromEntries(
      highlight("(VecAdd + 42 x)")
        .filter((t) => t.kind !== "whitespace")
        .map((t) => [t.text, t.kind]),
    );
    expect(kinds["("]).toBe("paren");
    expect(kinds["VecAdd"]).toBe("vec-op");
    expect(kinds["+"]).toBe("arith-op");
    expect(kinds["42"]).toBe("number");
    expect(kinds["x"]).toBe("variable");
  });
  it("treats negative decimals as numbers", () => {
    const t = highlight("-3.5").find((x) => x.text === "-3.5");
    expect(t?.kind).toBe("number");
  });
});

describe("prettyPrint", () => {
  it("keeps short forms on one line", () => {
    expect(prettyPrint("(+ a b)")).toBe("(+ a b)");
  });
  it("is parse-equivalent to the input (whitespace-insensitive round trip)", () => {
    const src = "(VecAdd x (Vec a b c) (Vec d e f) (Vec g h i) (Vec j k l m n o p))";
    expect(parse(prettyPrint(src, 20))).toEqual(parse(src));
  });
  it("falls back to the raw string on malformed input", () => {
    expect(prettyPrint("(+ a b")).toBe("(+ a b");
  });
});

describe("summarize", () => {
  it("returns a one-line head with an ellipsis when children are nested", () => {
    expect(summarize("(VecAdd id (Vec a b))")).toBe("(VecAdd id …)");
  });
  it("keeps flat forms intact", () => {
    expect(summarize("(+ a b)")).toBe("(+ a b)");
  });
});

describe("countOperations", () => {
  it("tallies only operator tokens", () => {
    expect(countOperations("(+ (* a b) (* a c))")).toEqual({ "+": 1, "*": 2 });
  });
  it("returns an empty map for a variable-only expression", () => {
    expect(countOperations("x")).toEqual({});
  });
});
