# Grammar-constrained structured output

On `/v1/chat/completions`, TensorSharp compiles the JSON schema in
`response_format` into a grammar. When the grammar is active, the sampler
excludes tokens that cannot continue a valid document. A length stop can
still leave an incomplete document. See [Limits worth knowing](#limits-worth-knowing)
for schema coverage, fallback behavior and `/v1/responses`.

## Why this replaced prompt-and-repair

The previous implementation asked the model for JSON in the system prompt, then
extracted the first balanced object from whatever came back. That can salvage a
markdown fence or a chatty preamble, but it cannot make the model use the right
types, respect an enum, honour `required`, or leave out a property the schema
forbids. Any consumer that depends on the shape — function calling above all —
fails on the difference.

Constrained decoding removes the failure mode instead of compensating for it: a
token that cannot continue a valid document has no probability mass to be
sampled from.

## Measured

Qwen3.5-9B-Q8_0 on an RTX 3080 Laptop, `ggml_cuda`, temperature 1.3 / top-p 0.98,
8 adversarial prompts × 4 repeats = 32 requests per cell. The prompts actively
invite trouble: they ask for preambles, markdown fences, extra fields, and
out-of-enum values. Schemas use closed objects (`additionalProperties: false`),
enums, bounded integers, `pattern`, and nested objects.

| Mode | Constrained | Valid JSON | Schema-conformant | Decode |
|---|---|---:|---:|---:|
| `json_schema` | **on** | **32/32** | **32/32** | 25.8 tok/s |
| `json_schema` | off | 29/32 | 29/32 | 25.0 tok/s |
| `json_object` | **on** | 32/32 | 32/32 | 30.7 tok/s |
| `json_object` | off | 32/32 | 32/32 | 30.6 tok/s |

Reading it: `json_schema` is where the guarantee pays — three responses that the
repair layer let through as non-conformant are now impossible. `json_object` is
the easy case, and the old path already handled it; the value there is that it
now holds by construction rather than by luck. **Throughput is unchanged**, which
is the point of the caching described below.

Masking cost, measured against the real 248,320-token vocabulary:

| Stage | Cost |
|---|---|
| Vocabulary trie build (once per model) | 466 ms, 592,073 nodes |
| Token mask, first visit to a parser state | ~30 ms |
| Token mask, cached state | 0.03 µs |
| Applying a mask to 248,320 logits | 45 µs / token |

At 30 tok/s decode, 45 µs is 0.14% of a step.

## How it works

Three pieces, in `TensorSharp.Runtime/Grammar/`:

1. **Grammar + GBNF parser** (`Grammar.cs`, `GbnfParser.cs`) — llama.cpp's GBNF
   element model, so grammars are portable between the two engines. Rules are
   flattened into one array so a parse position is a single `int`.
2. **Pushdown matcher** (`GrammarMatcher.cs`) — tracks the *set* of viable parse
   stacks, because a grammar is ambiguous in general. The stacks share their lower
   levels: written out one by one they would double with each level that a reply nests
   where two alternatives begin alike (an expression whose two kinds of node both start
   with their left side). UTF-8 is decoded incrementally, so a multi-byte character split
   across byte-fallback tokens still matches.
3. **Token masking** (`GrammarTokenVocabulary.cs`, `GrammarConstraint.cs`) — see
   below.

`JsonSchemaGrammarCompiler.cs` compiles JSON Schema to GBNF, with
`RegexToGbnf.cs` translating the supported `pattern` subset, and
`GrammarLibrary.cs` caches the result per (grammar, tokenizer): the 64 grammars that
were used last, or those that take 256 MB with their masks. Tool calls use
the same matcher with a grammar specific to the model's protocol, such as
[DeepSeek V4.1's DSML](models/deepseek41.md#chat-tools-and-json).

### Required and named tool calls

On `/v1/chat/completions`, use `"tool_choice": "required"` for a call to a
function declared in `tools`, or
`"tool_choice": {"type":"function","function":{"name":"get_weather"}}`
to select one. Missing client declarations and unknown names return HTTP 400.

DeepSeek V4.1, MiniMax-M3, LFM3 and the Qwen4 template enforce those choices
during decoding. For Qwen4 and LFM3, [the XML grammar](../TensorSharp.Runtime/Grammar/QwenXmlToolGrammar.cs)
starts at the first token, or after `</think>` when thinking is enabled.
A named choice or `"parallel_tool_calls": false` limits it to one call.
Qwen 3.8 Flash Next shares Qwen4's architecture ID, but the template check in
the same file leaves Flash Next unconstrained. The Anthropic Messages endpoint
uses the same grammar selection for `any` and `tool`.

### Calls the model opens itself

With `tool_choice` `auto`, or none given, Qwen4 and LFM3 are held to a call once
they open one, as llama.cpp's server does. The reply is free until the model
writes `<tool_call>` (after `</think>` when it reasons). From there it can only
write that call to its close tag, and then another call or the end of the turn:
it cannot end the turn inside a call. Qwen4 sometimes did, with `</function` as
the last thing it wrote, and the client got no call. This holds on every route
that offers tools and in the host's own tool loop (skills, code tools,
sub-agents). The command-line chat runs a loop of its own, without it.

- The function is a declared one, its required parameters are present in any
  order, and values have their declared type (`null` is accepted for an optional
  parameter). Undeclared parameters are taken where the schema allows them. The
  inside of an object or an array is any JSON, not the nested schema.
- What is not such a call goes on without a grammar: a tag that is only
  mentioned, a call written as JSON, a text value that contains `</parameter>`.
- `parallel_tool_calls: false` (Anthropic: `disable_parallel_tool_use`) allows
  one call.
- A tool list that cannot be written as a grammar never fails the request: the
  reply stays free, and the server log says why.
- `max_tokens` can still cut a call off (`finish_reason: "length"`, no call is
  returned).
- A reply that never writes `<tool_call>` is not held: no grammar starts, and
  llama.cpp's would not either. Qwen4 sometimes writes a call in another form. A
  complete `<function_calls>` block is still
  [read as a call](models/qwen4.md#architecture-and-execution); a tag with the
  function's name (`<lookup_order>`) reaches the client as text.
- A call written inside unclosed reasoning is not held. llama.cpp's server holds
  that one, because it also starts at a `<tool_call>` in the reasoning.

Until the model opens a call the request runs as it does without a grammar: no
mask, greedy picks on the device, the same drafts. Inside a call each drawn token is
checked, and a mask is computed only when the grammar refuses it. The grammar is
made beside the prompt, once for the requests that declare the same tools.

### The masking layer

The obvious implementation — llama.cpp's — tests all V tokens against the grammar
every step. At a 248k vocabulary that is 248k grammar walks per generated token.
TensorSharp instead borrows the structure xgrammar and outlines use:

- **A byte trie over the vocabulary.** Tokens share prefixes, so a first byte is
  tested once for every token beginning with it, and rejecting a prefix prunes
  its whole subtree.
- **A mask cache keyed on the parser state.** JSON generation cycles through a
  handful of states ("expecting a key", "inside a string", "after a comma"), so
  in steady state producing a mask is a dictionary lookup. A string with a counted
  pattern has another state at every character; past 128 MB a grammar's cache
  starts anew.
- **A transition memo**, so the trie walk does not re-derive the same character
  transition once per node.

The trie mask is verified against the brute-force per-token reference in the test
suite and was checked to agree exactly on all 248,320 tokens across seven parse
prefixes.

## Supported schema keywords

Enforced: `type` (single or union), `enum`, `const`, `properties`, `required`,
`additionalProperties`, `items`, `prefixItems`, `minItems`/`maxItems`, `anyOf`,
`oneOf`, `allOf`, `$ref`/`$defs` including recursive schemas,
`minLength`/`maxLength`, `pattern` (regex subset), the `date` / `time` /
`date-time` / `uuid` formats, and on integers `minimum`/`maximum` and their
exclusive forms.

A value may be described in several places: by the keywords of its schema, by the parts
of an `allOf`, and by an `anyOf` or a `oneOf` beside them. What they say holds together.
An object has the properties of all of them, each once and as every place describes it; a
string or a list keeps the lengths of all, a number the bounds; lists of values come down
to the values that are in each; and of several types those are left that all allow. The
parts may be references and have parts of their own. Alternatives are multiplied out: an
object has one form for each way to choose among them, and with more than 64 it may be any
object.

A `$ref` stands for the place of the document that it names, which may lie in a list
(`#/$defs/shape/anyOf/1`); special characters of a name may be percent-encoded or not.
Keywords beside a `$ref` are ignored. A definition may be built on the one that it lies in,
as a node whose child is a node with a rank.

The bounds of an integer hold to the last digit, at any size. A tuple (`prefixItems`) has
all the items that are described one by one, unless a `minItems` says that it may have
fewer. A schema that names properties and no `type` describes an object, and one with
`items` a list. By the letter of JSON Schema a tuple may always have fewer items, and such
a schema says nothing of other values; few who write one mean that.

Properties come in the order of the schema, the required ones first; of the optional ones
any may be left out. A number may have 39 digits before the point (a 128-bit integer),
28 behind it and three in its exponent. A string cannot hold half of a surrogate pair:
the escape of a first half goes on to the second.

Property names and the values of `enum` and `const` are offered in their own
characters (`正面`, `don't`, `R&D`), with a backslash only where JSON needs one. The
content of a checked reply comes back in the same way.

Refused with a 400, because a context-free grammar cannot express them: `not`,
`if`/`then`/`else`, `dependentSchemas`, `dependentRequired`, `multipleOf`,
`patternProperties`. Refusing beats silently ignoring — a caller is never told a
constraint was applied when it was not. The parts of an `allOf` or a `oneOf` are not
searched for them. There the properties that `then`, `else` and `dependentSchemas` name may
appear with any value, and the others say nothing.

Also refused with a 400: bounds with nothing between them (`minLength` above
`maxLength`, and so for items and numbers), and a schema that leads back to itself with no value in
between (`{"$ref": "#"}`, or two definitions that only refer to each other),
because it describes no document. A definition may refer to itself from a property
or from `items`; the reply is then checked up to 256 levels deep. A schema may
have 10 levels, 5,000 properties, 1,000 enum values, and 100,000 schemas counting
a definition each time it is referred to.

A schema whose grammar would nest thousands of levels deep gets none (a chain of
that many definitions, each a reference to the next, inside a `oneOf` that is not
walked for these limits). Neither does one whose grammar would be longer than 16 million
characters; 4,900 properties with names of twenty come to 400,000. The parts that are put
together on the way count as well: a property that a thousand parts of an `allOf` describe
is too much, and so are definitions that are each made of the next ten times over, five
deep. Such a reply is checked when it is complete, like that of any schema without a grammar.

A `pattern` is a search, as JSON Schema defines it: without `^` or `$` anything may
stand before the match or after it. `\d`, `\w`, `\s` and `.` are those of ECMA-262.
It is compiled to the states of a deterministic automaton, so that a reply costs the
same however many ways it matches. `minLength` and `maxLength` beside it hold too, as
do several patterns of one string in an `allOf`. A string with both a `pattern` and a
`format` is held to the pattern, which every validator checks. A `time` may have an
offset or none; a `date-time` has one.

The pattern speaks of the string, and the reply may write it in any way that JSON has:
`\/` for a slash, `\u00e9` for `é`. Only where nothing but ASCII letters, digits and
signs can follow must they be written as themselves.

Every copy of a counted part is a rule of the grammar. A `maxLength` or `maxItems`
above 100,000 is therefore as good as none, and a `minLength` or `minItems` ends
there. All counts of a schema together have 500,000 copies, and those up to 1,000 have
400,000 more: a short list keeps its length behind several long texts.

**Anything not modelled is relaxed, never approximated.** An unsupported regex
construct (lookaround, a backreference, a lazy quantifier, `\b`, `\p{…}`, an anchor
inside the pattern, half of a surrogate pair) widens to an unconstrained string rather
than compiling to a nearly-right grammar. So does a pattern whose automaton would be too
large, such as `^(a|b)*a(a|b){30}$`, which has to remember the last 31 characters; one
that would be too large only together with the string's lengths holds without them. A
grammar that is too tight is far worse than one that is too loose: it makes valid output
unreachable and the request fails mid-string.

## Limits worth knowing

- **The grammar cannot guarantee the document fits in `max_tokens`.** End-of-
  sequence stays masked until the JSON is complete, so a budget that is too small
  truncates mid-object and the response is invalid after all. Measured: at
  `max_tokens: 300` and temperature 1.3, prompts asking for "a long preamble"
  filled the budget inside a string value. Give structured requests headroom.
- **Property order is fixed** to the schema's declared order. Permuting *n*
  optional keys would need *n!* alternates.
- **`oneOf` is compiled as `anyOf`.** "Exactly one" needs negation. Beside the
  `properties` of an object that is closed (`additionalProperties: false`, which every
  object that the check walks must have) neither `oneOf` nor `allOf` takes part: the
  grammar and the check of the reply both follow the properties. One without properties
  of its own has those of its parts.
- **Of an `anyOf` the check takes the variant that fits best**: one that takes the value as
  it is, or else the one that leaves out the fewest properties and then fills in the
  fewest nulls. What `oneOf`, `allOf`, `pattern`, lengths and bounds say is held by the
  grammar only; the check does not look at them.
- **An `enum` beside a `type` offers the values the type allows.** With
  `{"type": "string", "enum": ["a", null]}` the reply is never `null`; write
  `"type": ["string", "null"]` to allow it.
- Under `--tp N` and on non-GGML backends the constraint applies normally; it
  operates on logits and is independent of the compute backend.
- **Only `/v1/chat/completions` attaches the grammar.** On `/v1/responses`,
  `text.format` gets the same prompt instruction and output validation (HTTP 422
  on a non-streaming request when the result does not conform; a streamed
  response ends with `response.failed`), but decoding is not constrained. There,
  `text.format` cannot be combined with reasoning or with tools (HTTP 400).
- **`response_format` cannot be combined with active `tools`** (HTTP 400).
  Sending `"tool_choice": "none"` drops the tools, so a request that still
  carries its tool catalog can ask for JSON after a tool round. Requested
  skills are allowed and are written into the prompt instead of being offered
  as tools. The prompt instruction still runs alongside the grammar.
- **A whole reply is validated, a streamed one is not held for it.** A
  non-streaming reply that does not conform returns HTTP 422. A streamed reply
  is sent as it is generated, in the model's own spacing, because the grammar
  has already shaped every piece; when `max_tokens` cuts it short, the stream
  ends with finish reason `length`. What was sent of a `json_schema` reply is
  checked when it ends: for the little a grammar does not express, such as a reply of a
  recursive schema that nests more than 256 levels deep, the stream ends with an `error` of
  type `invalid_response_error` instead of a finish reason. A `json_schema` reply is still
  collected, validated and sent in one piece (or answered with HTTP 422) where
  its grammar does not apply from the first token: with `"think": true`, when no
  grammar could be built, with a block-diffusion model, and when the answer is
  held for its knowledge sources. So is one with `stop` strings, which can cut
  the document short without the finish reason saying so, and one whose schema
  root allows more than an object (`["object", "null"]`; the reply is an object
  all the same). There its reasoning is not streamed either.
- **`response_format` with `"think": true`** is accepted only on families whose
  protocol declares where the answer starts after reasoning. These include
  Gemma 4, Qwen 3.5/3.6/3.8, Qwen 3.8 Flash Next, Qwen4, LFM3, GPT-OSS,
  Muse-Glimmer (including 1.5), Muse Spark, DeepSeek V4.1, MiniMax-M3,
  GLM-5.3-Flash and Nemotron-H. See `ThinkingGrammarActivationTrigger` in
  [the protocol registry](../TensorSharp.Runtime/ChatProtocolRegistry.cs).
  The grammar starts at the answer boundary and skips leading whitespace.
  Without a boundary, an explicit request to think returns HTTP 400. If only
  `reasoning_effort` asked for thinking, the server disables thinking for
  this request and keeps the JSON constraint.
- **A schema the compiler cannot turn into a grammar** falls back to the
  first-token nudge, and a warning is logged. A reply that does not begin with the
  document has no such first token (a `think` request on the families above, and every
  reply of a model that writes a header first): it is only checked when it is complete.

## Using it

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0",
    "messages": [{"role": "user", "content": "Weather in Lima, as json."}],
    "max_tokens": 600,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "weather",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "location":      {"type": "string"},
            "temperature_c": {"type": "integer", "minimum": -60, "maximum": 60},
            "conditions":    {"type": "string", "enum": ["sunny","cloudy","rain","snow"]}
          },
          "required": ["location", "temperature_c", "conditions"],
          "additionalProperties": false
        }
      }
    }
  }'
```

A raw GBNF grammar can also be used directly from code:

```csharp
var grammar = Grammar.Parse("root ::= \"yes\" | \"no\"");
samplingConfig.Grammar = new GrammarConstraint(grammar, tokenizer);
```
