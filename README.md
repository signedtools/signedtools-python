# signedtools

**From [signedtools.com](https://signedtools.com)**: the official Python package for the SignedTools service.

Exact, signed answers for AI models.

[SignedTools](https://signedtools.com) is a hosted service of over 1,200 deterministic tools
(finance, statistics, engineering, physics, dates, units and more) that AI models call instead
of guessing. Every answer comes with a signed receipt saying which tool, version and rules
produced it. This package makes the service easy to use from Python and from AI apps, and
bundles about 140 maths and physics tools that run on your own computer.

```
pip install signedtools
```

## Connect an AI app (no code)

The service speaks MCP, so apps like Claude, Cursor and VS Code connect to a URL:

```
signedtools mcp-config claude-code      # or claude-desktop, cursor, vscode, generic
```

prints exactly what to run or paste. Add `--domain physics` to give the app only one area's
tools.

## Call tools from Python

```python
from signedtools import Client

st = Client()

st.search("how much house can I afford")        # find tools in plain words
# [{'name': 'finance.home_affordability', ...}, ...]

r = st.call("finance.loan_payment", principal="350000", annual_rate="0.065", years="30")
r["payment_rounded"]    # '2212.24'
r.verify()              # True: the signed receipt checks out, offline
```

Numbers go in as text (`"0.065"`), so nothing is lost to floating point.

Common slips in argument names are read under the real name: `annualRate`, `amount` for
`principal`, or arguments wrapped in `{"arguments": {...}}`. `r.notes` says what was read
differently, and warns about a rate sent as a percent (`6.5` instead of `0.065`). A name that
can't be placed gets an error that suggests the right one and lists what the tool takes.

## Give the tools to a model

`definitions()` turns tools into the format your model takes, and `run_tool_call()` runs
the calls it makes:

```python
tools = st.definitions("mortgage payment", style="openai")   # or "anthropic", "mcp"
# ... pass `tools` to your model; for each tool call it returns:
result = st.run_tool_call(call.name, call.arguments)          # arguments as dict or JSON
```

`style="openai"` also suits Ollama, vLLM, LM Studio and other OpenAI-compatible servers, so a
small model running on your laptop can use exact tools.

## Run maths and physics locally

About 150 tools run on your computer with no network: exact arithmetic and fractions,
number theory, matrices and linear systems, polynomials, permutations, and physics (motion,
waves, circuits, gases, orbits, optics, modern physics). With the `algebra` extra you also
get algebra and calculus: expanding, factoring, simplifying, solving equations and systems,
complex numbers, conic sections, domains and asymptotes of functions, inverse and composite
functions, binomial terms, facts about a polynomial's roots, null spaces and Gram-Schmidt,
derivatives, integrals, limits, series and differential equations.

```
pip install "signedtools[algebra]"     # sympy: algebra, calculus, logic, the calculator
pip install "signedtools[units]"       # pint: unit conversion
pip install "signedtools[all]"         # everything
```

```python
st = Client(local="auto")              # local when the tool is bundled, hosted otherwise

st.call("algebra.expand", expression="(x + 2y - 3z + 1)^5")["result"]   # all 56 terms, exact
st.call("algebra.evaluate", expression="pi^2*E*I/(K*L)^2",
        values={"E": "200e9", "I": "8e-6", "K": "1", "L": "3"})["decimal"]
# '1754596.33797144'  (Euler buckling load in newtons)
```

The local tools are the service's own code, so they give the same answers, but local answers
are not signed: only the hosted service holds the signing key. Use `local=False` (the
default) when you need a receipt.

In formulas, `e`, `E` and `I` mean Euler's number and the imaginary unit unless you give them
values or name them as variables; answers say when they were read as constants.

## Check a receipt

```python
from signedtools import check

check(r)        # {'valid': True, 'signature_valid': True, 'output_matches': True, ...}
```

or from the command line, for an answer saved with `signedtools call ... > answer.json`:

```
signedtools verify answer.json
```

The service's public key is pinned in the package, so checking needs no network.

## Command line

```
signedtools search "is this number prime"
signedtools call math.fraction op=add a=1/3 b=1/6
signedtools call algebra.solve '{"equation": "x^2 = 2x + 3"}' --local
signedtools describe physics.projectile
signedtools tools --local
```

## Licence

Apache License 2.0. The hosted service is a separate product; "SignedTools" is not licensed
for use as a name for other products.
