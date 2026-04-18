## Rejection reason block

For each candidate the verifier rejected this iteration:

Expression: `{expression}`
Layer that rejected: {layer}
Detail: {detail}

Rules for the next iteration:

- On `parse` rejection, the candidate was syntactically invalid.
  Check arity, head names, and rotation-literal constraints more
  carefully before emitting.
- On `random` rejection, the candidate was semantically wrong on a
  concrete input. The transformation family is suspect - do not
  retry the same algebraic identity.
- On `smt` rejection, the candidate was subtly inequivalent. SMT's
  counterexample is authoritative; treat the identity you used as
  disproved for this baseline.
- On multiple rejections with the same detail, stop exploring that
  family entirely for the remaining iterations.
