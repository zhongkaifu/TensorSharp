// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Linq;
using System.Text;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// Minimal Jinja2 template renderer for LLM chat templates loaded from GGUF files.
    /// Supports: for/endfor, if/elif/else/endif, set, {{ output }}, {# comments #},
    /// whitespace control ({%- / -%}), dict/array access, comparisons, boolean logic,
    /// filters (trim, length, default, first, last, upper, lower, capitalize), method calls (.items(), .get()),
    /// string concatenation, loop variables (loop.first, loop.last, loop.index, loop.index0),
    /// array slicing, 'in' operator, 'is defined' / 'is not defined', ternary expressions.
    /// </summary>
    public sealed class Jinja2Template
    {
        #region Segment / AST types

        private enum SegKind { Text, Output, Block }

        private readonly struct Seg
        {
            public readonly SegKind Kind;
            public readonly string Body;
            public readonly bool TrimBefore;
            public readonly bool TrimAfter;

            public Seg(SegKind kind, string body, bool trimBefore, bool trimAfter)
            {
                Kind = kind;
                Body = body;
                TrimBefore = trimBefore;
                TrimAfter = trimAfter;
            }
        }

        private abstract class Node { }
        private sealed class TextNode : Node { public string Text = string.Empty; }
        private sealed class OutputNode : Node { public string Expr = string.Empty; }
        private sealed class SetNode : Node { public string VarName = string.Empty; public string ValueExpr = string.Empty; }
        private sealed class SetBlockNode : Node
        {
            // {% set var %}...{% endset %} : captures the rendered body into 'var'.
            public string VarName = string.Empty;
            public string? FilterExpr; // optional trailing filters, e.g. "trim" in {% set x | trim %}
            public List<Node> Body = new();
        }
        private sealed class ForNode : Node
        {
            public string VarName = string.Empty;
            public string? VarName2; // optional second var for tuple unpacking (key, value)
            public string IterExpr = string.Empty;
            public List<Node> Body = new();
        }
        private sealed class IfNode : Node
        {
            public List<(string? Cond, List<Node> Body)> Branches = new();
        }
        private sealed class MacroNode : Node
        {
            public string Name = string.Empty;
            public string Args = string.Empty;
            public List<Node> Body = new();
        }

        #endregion

        private readonly List<Node> _nodes;

        public Jinja2Template(string template)
        {
            _nodes = Parse(Tokenize(template));
        }

        public string Render(Dictionary<string, object> context) => Render(context, out _);

        /// <summary>
        /// Render, and report every message the template passed to <c>raise_exception</c>.
        /// The render does not stop at one (see <c>EvalExpr</c>); the list is empty when
        /// the template raised nothing.
        /// </summary>
        public string Render(Dictionary<string, object> context, out IReadOnlyList<string> raised)
        {
            var sb = new StringBuilder();
            var ctx = new Context(context);
            RenderNodes(_nodes, ctx, sb);
            raised = (IReadOnlyList<string>?)ctx.Raised ?? Array.Empty<string>();
            return sb.ToString();
        }

        #region Tokenizer

        private static List<Seg> Tokenize(string tmpl)
        {
            var segs = new List<Seg>();
            int i = 0;

            while (i < tmpl.Length)
            {
                int next = FindTag(tmpl, i);
                if (next < 0)
                {
                    segs.Add(new Seg(SegKind.Text, tmpl.Substring(i), false, false));
                    break;
                }

                if (next > i)
                    segs.Add(new Seg(SegKind.Text, tmpl.Substring(i, next - i), false, false));

                char c2 = tmpl[next + 1];
                if (c2 == '#')
                {
                    int end = tmpl.IndexOf("#}", next + 2, StringComparison.Ordinal);
                    if (end < 0) throw new FormatException("Unclosed comment tag.");
                    bool tb = next + 2 < tmpl.Length && tmpl[next + 2] == '-';
                    bool ta = end >= 2 && tmpl[end - 1] == '-';
                    segs.Add(new Seg(SegKind.Text, "", tb, ta));
                    i = end + 2;
                }
                else
                {
                    string closeTag = c2 == '{' ? "}}" : "%}";
                    SegKind kind = c2 == '{' ? SegKind.Output : SegKind.Block;
                    int bodyStart = next + 2;
                    bool tb = bodyStart < tmpl.Length && tmpl[bodyStart] == '-';
                    if (tb) bodyStart++;

                    int end = tmpl.IndexOf(closeTag, bodyStart, StringComparison.Ordinal);
                    if (end < 0) throw new FormatException($"Unclosed {closeTag} tag.");
                    bool ta = end > 0 && tmpl[end - 1] == '-';
                    int bodyEnd = ta ? end - 1 : end;

                    string body = tmpl.Substring(bodyStart, bodyEnd - bodyStart).Trim();
                    segs.Add(new Seg(kind, body, tb, ta));
                    i = end + 2;
                }
            }

            ApplyTrimming(segs);
            return segs;
        }

        private static int FindTag(string s, int from)
        {
            for (int i = from; i < s.Length - 1; i++)
            {
                if (s[i] == '{' && (s[i + 1] == '{' || s[i + 1] == '%' || s[i + 1] == '#'))
                    return i;
            }
            return -1;
        }

        private static void ApplyTrimming(List<Seg> segs)
        {
            for (int i = 0; i < segs.Count; i++)
            {
                if (segs[i].Kind != SegKind.Text) continue;
                string t = segs[i].Body;

                if (i + 1 < segs.Count && segs[i + 1].TrimBefore)
                    t = t.TrimEnd();
                if (i > 0 && segs[i - 1].TrimAfter)
                    t = t.TrimStart();

                segs[i] = new Seg(SegKind.Text, t, segs[i].TrimBefore, segs[i].TrimAfter);
            }
        }

        #endregion

        #region Parser

        private static List<Node> Parse(List<Seg> segs)
        {
            int pos = 0;
            return ParseNodes(segs, ref pos, null);
        }

        private static List<Node> ParseNodes(List<Seg> segs, ref int pos, string? endTag)
        {
            var nodes = new List<Node>();

            while (pos < segs.Count)
            {
                var seg = segs[pos];

                if (seg.Kind == SegKind.Text)
                {
                    if (seg.Body.Length > 0)
                        nodes.Add(new TextNode { Text = seg.Body });
                    pos++;
                    continue;
                }

                if (seg.Kind == SegKind.Output)
                {
                    nodes.Add(new OutputNode { Expr = seg.Body });
                    pos++;
                    continue;
                }

                string body = seg.Body;

                if (endTag != null && MatchesEndTag(body, endTag))
                    return nodes;

                if (body.StartsWith("macro "))
                {
                    pos++;
                    var macroNode = ParseMacro(body, segs, ref pos);
                    nodes.Add(macroNode);
                }
                else if (body.StartsWith("for "))
                {
                    pos++;
                    var forNode = ParseFor(body, segs, ref pos);
                    nodes.Add(forNode);
                }
                else if (body.StartsWith("if ") || body == "if")
                {
                    pos++;
                    var ifNode = ParseIf(body, segs, ref pos);
                    nodes.Add(ifNode);
                }
                else if (body.StartsWith("set "))
                {
                    if (IsBlockSet(body))
                    {
                        pos++;
                        var blockNode = ParseSetBlock(body, segs, ref pos);
                        nodes.Add(blockNode);
                    }
                    else
                    {
                        var setNode = ParseSet(body);
                        nodes.Add(setNode);
                        pos++;
                    }
                }
                else if (body == "endif" || body == "endfor" || body == "endmacro" || body == "endset" ||
                         body.StartsWith("elif ") || body == "elif" || body == "else")
                {
                    return nodes;
                }
                else
                {
                    pos++;
                }
            }

            return nodes;
        }

        private static bool MatchesEndTag(string body, string tag)
        {
            return body == tag || (tag == "endif" && (body == "elif" || body.StartsWith("elif ") || body == "else"))
                || (tag == "endfor" && body == "endfor")
                || (tag == "endmacro" && body == "endmacro")
                || (tag == "endset" && body == "endset");
        }

        private static ForNode ParseFor(string header, List<Seg> segs, ref int pos)
        {
            // "for x in expr" or "for k, v in expr"
            string rest = header.Substring(4).Trim();
            int inIdx = FindKeyword(rest, " in ");
            if (inIdx < 0) throw new FormatException($"Invalid for: {header}");

            string varPart = rest.Substring(0, inIdx).Trim();
            string iterExpr = rest.Substring(inIdx + 4).Trim();

            string var1 = varPart;
            string? var2 = null;
            int comma = varPart.IndexOf(',');
            if (comma >= 0)
            {
                var1 = varPart.Substring(0, comma).Trim();
                var2 = varPart.Substring(comma + 1).Trim();
            }

            var body = ParseNodes(segs, ref pos, "endfor");
            if (pos < segs.Count && segs[pos].Body == "endfor") pos++;

            return new ForNode { VarName = var1, VarName2 = var2, IterExpr = iterExpr, Body = body };
        }

        private static MacroNode ParseMacro(string header, List<Seg> segs, ref int pos)
        {
            // "macro name(args)"
            string rest = header.Substring(6).Trim();
            string name = rest, args = "";
            int paren = rest.IndexOf('(');
            if (paren >= 0)
            {
                name = rest.Substring(0, paren).Trim();
                int close = rest.IndexOf(')', paren);
                args = close > paren ? rest.Substring(paren + 1, close - paren - 1) : "";
            }

            var body = ParseNodes(segs, ref pos, "endmacro");
            if (pos < segs.Count && segs[pos].Body == "endmacro") pos++;

            return new MacroNode { Name = name, Args = args, Body = body };
        }

        private static int FindKeyword(string s, string kw)
        {
            int idx = 0;
            while (true)
            {
                int found = s.IndexOf(kw, idx, StringComparison.Ordinal);
                if (found < 0) return -1;
                // make sure it's not inside quotes
                if (!InsideQuotes(s, found)) return found;
                idx = found + 1;
            }
        }

        private static bool InsideQuotes(string s, int pos)
        {
            bool inSingle = false, inDouble = false;
            for (int i = 0; i < pos; i++)
            {
                if (s[i] == '\'' && !inDouble) inSingle = !inSingle;
                else if (s[i] == '"' && !inSingle) inDouble = !inDouble;
            }
            return inSingle || inDouble;
        }

        private static IfNode ParseIf(string header, List<Seg> segs, ref int pos)
        {
            string cond = header.Length > 3 ? header.Substring(3).Trim() : "true";
            var branches = new List<(string? Cond, List<Node> Body)>();

            var body = ParseNodes(segs, ref pos, "endif");
            branches.Add((cond, body));

            while (pos < segs.Count)
            {
                string tag = segs[pos].Body;
                if (tag == "endif") { pos++; break; }
                if (tag == "else")
                {
                    pos++;
                    body = ParseNodes(segs, ref pos, "endif");
                    branches.Add((null, body));
                    if (pos < segs.Count && segs[pos].Body == "endif") pos++;
                    break;
                }
                if (tag.StartsWith("elif ") || tag == "elif")
                {
                    string elifCond = tag.Length > 5 ? tag.Substring(5).Trim() : "true";
                    pos++;
                    body = ParseNodes(segs, ref pos, "endif");
                    branches.Add((elifCond, body));
                }
                else
                {
                    break;
                }
            }

            return new IfNode { Branches = branches };
        }

        private static SetNode ParseSet(string body)
        {
            // "set var = expr"
            string rest = body.Substring(4).Trim();
            int eq = rest.IndexOf('=');
            if (eq < 0) throw new FormatException($"Invalid set: {body}");
            return new SetNode
            {
                VarName = rest.Substring(0, eq).Trim(),
                ValueExpr = rest.Substring(eq + 1).Trim()
            };
        }

        /// <summary>
        /// Distinguish the block form "{% set var %}...{% endset %}" (captures rendered
        /// body into a variable) from the inline form "{% set var = expr %}". The inline
        /// form has a single '=' assignment operator right after the (dotted) target name.
        /// </summary>
        private static bool IsBlockSet(string body)
        {
            string rest = body.Substring(4); // strip "set "
            int i = 0;
            while (i < rest.Length && (char.IsLetterOrDigit(rest[i]) || rest[i] == '_' || rest[i] == '.'))
                i++;
            while (i < rest.Length && char.IsWhiteSpace(rest[i]))
                i++;
            // Inline assignment: a single '=' that is not part of '==', '<=', '>=', '!='.
            bool inlineAssign = i < rest.Length && rest[i] == '=' &&
                                (i + 1 >= rest.Length || rest[i + 1] != '=');
            return !inlineAssign;
        }

        private static SetBlockNode ParseSetBlock(string header, List<Seg> segs, ref int pos)
        {
            // "set <target>" optionally followed by "| filter | filter2"
            string target = header.Substring(4).Trim();
            string varName = target;
            string? filterExpr = null;
            int pipe = target.IndexOf('|');
            if (pipe >= 0)
            {
                varName = target.Substring(0, pipe).Trim();
                filterExpr = target.Substring(pipe + 1).Trim();
            }

            var body = ParseNodes(segs, ref pos, "endset");
            if (pos < segs.Count && segs[pos].Body == "endset") pos++;

            return new SetBlockNode { VarName = varName, FilterExpr = filterExpr, Body = body };
        }

        #endregion

        #region Renderer

        private sealed class Context
        {
            private readonly List<Dictionary<string, object>> _scopes = new();

            /// <summary>Messages the template passed to <c>raise_exception</c>, in order.</summary>
            public List<string>? Raised { get; set; }

            public Context(Dictionary<string, object> global)
            {
                _scopes.Add(global);
            }

            public void Push() => _scopes.Add(new Dictionary<string, object>());
            public void Pop() => _scopes.RemoveAt(_scopes.Count - 1);

            public void Set(string name, object value) =>
                _scopes[_scopes.Count - 1][name] = value;

            public bool TryGet(string name, [MaybeNullWhen(false)] out object value)
            {
                for (int i = _scopes.Count - 1; i >= 0; i--)
                {
                    if (_scopes[i].TryGetValue(name, out var v))
                    {
                        value = v;
                        return true;
                    }
                }
                value = null!;
                return false;
            }

            public object? Get(string name) =>
                TryGet(name, out var v) ? v : null;

            public bool IsDefined(string name)
            {
                for (int i = _scopes.Count - 1; i >= 0; i--)
                    if (_scopes[i].ContainsKey(name)) return true;
                return false;
            }
        }

        private static void RenderNodes(List<Node> nodes, Context ctx, StringBuilder sb)
        {
            foreach (var node in nodes)
            {
                switch (node)
                {
                    case TextNode tn:
                        sb.Append(tn.Text);
                        break;
                    case OutputNode on:
                        var val = EvalExpr(on.Expr, ctx);
                        sb.Append(Stringify(val));
                        break;
                    case SetNode sn:
                    {
                        object? setVal = EvalExpr(sn.ValueExpr, ctx);
                        AssignVar(sn.VarName, setVal, ctx);
                        break;
                    }
                    case SetBlockNode sbn:
                    {
                        var inner = new StringBuilder();
                        RenderNodes(sbn.Body, ctx, inner);
                        object? captured = inner.ToString();
                        if (!string.IsNullOrEmpty(sbn.FilterExpr))
                        {
                            // Reuse the expression evaluator's filter-chain handling by
                            // binding the captured text to a synthetic variable.
                            ctx.Push();
                            ctx.Set("__setblock_capture__", captured!);
                            captured = EvalPrimary("__setblock_capture__ | " + sbn.FilterExpr, ctx);
                            ctx.Pop();
                        }
                        AssignVar(sbn.VarName, captured, ctx);
                        break;
                    }
                    case ForNode fn:
                        RenderFor(fn, ctx, sb);
                        break;
                    case IfNode ifn:
                        RenderIf(ifn, ctx, sb);
                        break;
                    case MacroNode mn:
                        ctx.Set(mn.Name, mn);
                        break;
                }
            }
        }

        private static void AssignVar(string varName, object? value, Context ctx)
        {
            int dotIdx = varName.IndexOf('.');
            if (dotIdx > 0)
            {
                string nsName = varName.Substring(0, dotIdx);
                string attrName = varName.Substring(dotIdx + 1);
                if (ctx.Get(nsName) is IDictionary<string, object> nsDict)
                    nsDict[attrName] = value!;
            }
            else
            {
                ctx.Set(varName, value!);
            }
        }

        private static void RenderFor(ForNode fn, Context ctx, StringBuilder sb)
        {
            var iterable = EvalExpr(fn.IterExpr, ctx);
            var items = ToList(iterable);
            int count = items.Count;

            ctx.Push();
            for (int i = 0; i < count; i++)
            {
                var item = items[i];

                if (fn.VarName2 != null && item is KeyValuePair<string, object> kvp)
                {
                    ctx.Set(fn.VarName, kvp.Key);
                    ctx.Set(fn.VarName2, kvp.Value);
                }
                else if (fn.VarName2 != null && item is IList<object> tuple && tuple.Count >= 2)
                {
                    ctx.Set(fn.VarName, tuple[0]);
                    ctx.Set(fn.VarName2, tuple[1]);
                }
                else
                {
                    ctx.Set(fn.VarName, item);
                }

                var loopVar = new Dictionary<string, object>
                {
                    ["index0"] = i,
                    ["index"] = i + 1,
                    ["first"] = i == 0,
                    ["last"] = i == count - 1,
                    ["length"] = count,
                    ["revindex0"] = count - 1 - i,
                    ["revindex"] = count - i,
                };
                if (i > 0) loopVar["previtem"] = items[i - 1];
                if (i < count - 1) loopVar["nextitem"] = items[i + 1];
                ctx.Set("loop", loopVar);

                RenderNodes(fn.Body, ctx, sb);
            }
            ctx.Pop();
        }

        private static void RenderIf(IfNode ifn, Context ctx, StringBuilder sb)
        {
            foreach (var (cond, body) in ifn.Branches)
            {
                if (cond == null || Truthy(EvalExpr(cond, ctx)))
                {
                    RenderNodes(body, ctx, sb);
                    return;
                }
            }
        }

        /// <summary>
        /// Invoke a Jinja2 macro: parse parameter declarations, bind arguments, render body.
        /// </summary>
        private static string CallMacro(MacroNode macro, string callArgsStr, Context ctx)
        {
            // Parse macro parameter declarations: "param1, param2=default_value, ..."
            var paramDefs = SplitArgs(macro.Args);
            var paramNames = new List<string>();
            var paramDefaults = new Dictionary<string, string>();
            foreach (var pd in paramDefs)
            {
                int eq = pd.IndexOf('=');
                if (eq > 0)
                {
                    string pname = pd.Substring(0, eq).Trim();
                    string pdefault = pd.Substring(eq + 1).Trim();
                    paramNames.Add(pname);
                    paramDefaults[pname] = pdefault;
                }
                else
                {
                    paramNames.Add(pd.Trim());
                }
            }

            // Parse call arguments: positional and named
            var callArgs = callArgsStr.Length > 0 ? SplitArgs(callArgsStr) : new List<string>();
            var namedArgs = new Dictionary<string, string>();
            var positionalArgs = new List<string>();
            foreach (var ca in callArgs)
            {
                int eq = ca.IndexOf('=');
                if (eq > 0 && !ca.Substring(0, eq).Trim().StartsWith("'") &&
                    !ca.Substring(0, eq).Trim().StartsWith("\"") &&
                    ca.Substring(0, eq).Trim().All(c => char.IsLetterOrDigit(c) || c == '_'))
                {
                    namedArgs[ca.Substring(0, eq).Trim()] = ca.Substring(eq + 1).Trim();
                }
                else
                {
                    positionalArgs.Add(ca);
                }
            }

            // Bind parameters to arguments in a new scope
            ctx.Push();
            for (int j = 0; j < paramNames.Count; j++)
            {
                string pname = paramNames[j];
                if (namedArgs.TryGetValue(pname, out string? namedExpr))
                {
                    ctx.Set(pname, EvalExpr(namedExpr, ctx)!);
                }
                else if (j < positionalArgs.Count)
                {
                    ctx.Set(pname, EvalExpr(positionalArgs[j], ctx)!);
                }
                else if (paramDefaults.TryGetValue(pname, out string? defaultExpr))
                {
                    ctx.Set(pname, EvalExpr(defaultExpr, ctx)!);
                }
                else
                {
                    ctx.Set(pname, null!);
                }
            }

            var sb = new StringBuilder();
            RenderNodes(macro.Body, ctx, sb);
            ctx.Pop();
            return sb.ToString();
        }

        #endregion

        #region Expression Evaluator

        private static object? EvalExpr(string expr, Context ctx)
        {
            expr = expr.Trim();
            if (expr.Length == 0) return null;

            // Ternary: value_expr if cond_expr [else else_expr]
            int ifIdx = FindTopLevelKeyword(expr, " if ");
            if (ifIdx > 0)
            {
                string valueExpr = expr.Substring(0, ifIdx);
                string rest = expr.Substring(ifIdx + 4);
                int elseIdx = FindTopLevelKeyword(rest, " else ");
                if (elseIdx >= 0)
                {
                    string condExpr = rest.Substring(0, elseIdx);
                    string elseExpr = rest.Substring(elseIdx + 6);
                    return Truthy(EvalExpr(condExpr, ctx))
                        ? EvalExpr(valueExpr, ctx)
                        : EvalExpr(elseExpr, ctx);
                }
                else
                {
                    return Truthy(EvalExpr(rest, ctx))
                        ? EvalExpr(valueExpr, ctx)
                        : "";
                }
            }

            return EvalOr(expr, ctx);
        }

        /// <summary>
        /// Python's <c>or</c>: the VALUE of the first truthy operand, or of the last one.
        ///
        /// <para>
        /// It used to return <c>true</c>/<c>false</c>, which is right only where the
        /// result is immediately tested. Jinja templates use <c>or</c> at least as often
        /// to pick a value - <c>{{ x or 'default' }}</c>, and in Gemma 4's template
        /// <c>{%- set thinking_text = message.get('reasoning') or
        /// message.get('reasoning_content') -%}</c> - and there the boolean is rendered
        /// into the prompt. That is not a hypothetical: with the reasoning field
        /// populated, every past assistant turn's thinking channel came out as the literal
        /// text <c>True</c>, which is both wrong in the prompt and, because it does not
        /// match what the model generated, enough to cost the whole conversation its KV
        /// prefix on the next turn.
        /// </para>
        /// </summary>
        private static object? EvalOr(string expr, Context ctx)
        {
            var parts = SplitTopLevel(expr, " or ");
            if (parts.Count == 1) return EvalAnd(parts[0], ctx);
            object? last = null;
            foreach (string p in parts)
            {
                last = EvalAnd(p, ctx);
                if (Truthy(last)) return last;
            }
            return last;
        }

        /// <summary>
        /// Python's <c>and</c>: the VALUE of the first falsy operand, or of the last one.
        /// Same reasoning as <see cref="EvalOr"/>.
        /// </summary>
        private static object? EvalAnd(string expr, Context ctx)
        {
            var parts = SplitTopLevel(expr, " and ");
            if (parts.Count == 1) return EvalNot(parts[0], ctx);
            object? last = null;
            foreach (string p in parts)
            {
                last = EvalNot(p, ctx);
                if (!Truthy(last)) return last;
            }
            return last;
        }

        private static object? EvalNot(string expr, Context ctx)
        {
            expr = expr.Trim();
            if (expr.StartsWith("not "))
                return !Truthy(EvalNot(expr.Substring(4), ctx));
            // `not(...)`: the operator written against its parenthesized operand, as the
            // Qwen 3.5 template does to find the last real user turn
            // (`if not(content.startswith('<tool_response>') and ...)`). It used to be
            // read as a call to a function named `not`, which evaluates to nothing, so
            // that template never found the user turn: it raised "No user query found
            // in messages." on every prompt and rendered the current turn's assistant
            // messages without the reasoning block the model generated them with.
            if (expr.StartsWith("not(", StringComparison.Ordinal)
                && FindClosing(expr, 3, '(', ')') == expr.Length - 1)
                return !Truthy(EvalNot(expr.Substring(3), ctx));
            return EvalComparison(expr, ctx);
        }

        private static object? EvalComparison(string expr, Context ctx)
        {
            // Handle 'is' type tests: defined, mapping, string, boolean, sequence, none, etc.
            int isIdx = FindTopLevelKeyword(expr, " is ");
            if (isIdx > 0)
            {
                string lhs = expr.Substring(0, isIdx).Trim();
                string rhs = expr.Substring(isIdx + 4).Trim();
                bool negated = rhs.StartsWith("not ");
                if (negated) rhs = rhs.Substring(4).Trim();
                bool result = EvalIsTest(lhs, rhs, ctx);
                return negated ? !result : result;
            }

            // Handle 'not in' BEFORE 'in'. The two keywords overlap - " not in "
            // contains " in " - so testing 'in' first matched the tail of every
            // 'not in' expression and split it as ("key not", "standard_keys").
            // EvalPrimary("key not") is not a value the context has, so the
            // membership test answered false for EVERY 'not in', and the 'not in'
            // branch below was unreachable code.
            //
            // What that cost, concretely: Gemma 4's shipped tool declaration macro
            // guards each parameter with {% if key not in standard_keys %}. With the
            // guard permanently false the loop body never ran, so every tool reached
            // the model declared as `properties:{}` - no parameter names, no types,
            // no descriptions - and the model had to guess the argument names of
            // every tool it was offered.
            int notInIdx = FindTopLevelKeyword(expr, " not in ");
            if (notInIdx > 0)
            {
                var needle = EvalPrimary(expr.Substring(0, notInIdx).Trim(), ctx);
                var haystack = EvalPrimary(expr.Substring(notInIdx + 8).Trim(), ctx);
                return !ContainsValue(haystack, needle);
            }

            // Handle 'in' operator
            int inIdx = FindTopLevelKeyword(expr, " in ");
            if (inIdx > 0)
            {
                var needle = EvalPrimary(expr.Substring(0, inIdx).Trim(), ctx);
                var haystack = EvalPrimary(expr.Substring(inIdx + 4).Trim(), ctx);
                return ContainsValue(haystack, needle);
            }

            string[] cmpOps = { "==", "!=", ">=", "<=", ">", "<" };
            foreach (string op in cmpOps)
            {
                int idx = FindTopLevelOp(expr, op);
                if (idx < 0) continue;
                // Operands are arithmetic expressions: `loop.index0 == messages|length - 1`
                // must compare against the difference, not against `messages|length`.
                var lhs = EvalAdditive(expr.Substring(0, idx).Trim(), ctx);
                var rhs = EvalAdditive(expr.Substring(idx + op.Length).Trim(), ctx);
                return Compare(lhs, rhs, op);
            }

            return EvalAdditive(expr, ctx);
        }

        /// <summary>
        /// Jinja2's operator levels below a comparison, loosest first: <c>+ -</c>, then
        /// <c>~</c>, then <c>* / // %</c>; each level is left-associative. The chain used to
        /// be split at the FIRST <c>~</c>/<c>+</c>/<c>-</c> and each side read as a bare
        /// primary, so <c>10 - 1 - n</c> was <c>10 - (1)</c>, <c>a - b + c</c> dropped the
        /// subtraction, and a comparison operand such as the <c>messages|length - 1</c> of
        /// <c>loop.index0 == messages|length - 1</c> lost its offset (the filter took the
        /// whole text and ignored the rest). <c>* // % /</c> were not parsed at all, so
        /// <c>loop.index0 % 2</c> evaluated to <c>loop.index0</c>.
        /// </summary>
        private static object? EvalAdditive(string expr, Context ctx)
        {
            expr = expr.Trim();
            int at = FindLastBinaryOp(expr, "+", "-");
            if (at > 0)
            {
                var lhs = EvalAdditive(expr.Substring(0, at), ctx);
                var rhs = EvalConcat(expr.Substring(at + 1), ctx);
                return expr[at] == '+' ? Add(lhs, rhs) : Subtract(lhs, rhs);
            }
            return EvalConcat(expr, ctx);
        }

        private static object? EvalConcat(string expr, Context ctx)
        {
            expr = expr.Trim();
            int at = FindLastBinaryOp(expr, "~");
            if (at > 0)
                return Stringify(EvalConcat(expr.Substring(0, at), ctx))
                    + Stringify(EvalMultiplicative(expr.Substring(at + 1), ctx));
            return EvalMultiplicative(expr, ctx);
        }

        private static object? EvalMultiplicative(string expr, Context ctx)
        {
            expr = expr.Trim();
            int at = FindLastBinaryOp(expr, "//", "*", "/", "%");
            if (at > 0)
            {
                string op = expr.Substring(at, expr[at] == '/' && expr[at + 1] == '/' ? 2 : 1);
                var lhs = EvalMultiplicative(expr.Substring(0, at), ctx);
                var rhs = EvalPrimary(expr.Substring(at + op.Length), ctx);
                return Multiply(lhs, rhs, op);
            }
            // Unary minus on a variable (`-n`); a numeric literal is read by EvalPrimary.
            if (expr.Length > 1 && expr[0] == '-' && !char.IsDigit(expr[1]) && expr[1] != '.')
            {
                var operand = EvalPrimary(expr.Substring(1), ctx);
                if (operand is int oi) return -oi;
                if (operand is double od) return -od;
            }
            return EvalPrimary(expr, ctx);
        }

        private static object? Add(object? lhs, object? rhs)
        {
            // list + list => concatenation (Python/Jinja2 semantics). Without
            // this the accumulator idiom every "build a list in a loop"
            // template uses --
            //     {%- set ns.items = ns.items + [x] -%}
            // -- fell through to Stringify() and turned the namespace member
            // into the literal text "System.Collections.Generic.List`1[
            // System.Object]", which then leaked into the rendered prompt
            // (Muse-Glimmer's "# Valid recipients:" system line) and into any
            // later `| join` on it.
            if (lhs is IList<object> llist && rhs is IList<object> rlist)
            {
                var sum = new List<object>(llist.Count + rlist.Count);
                sum.AddRange(llist);
                sum.AddRange(rlist);
                return sum;
            }
            if (lhs is string ls) return ls + Stringify(rhs);
            if (lhs is int li && rhs is int ri) return li + ri;
            // Numeric addition that is not int+int (a float on either side)
            // must stay numeric rather than degrade to text concatenation.
            if (IsNumber(lhs) && IsNumber(rhs)) return ToNumber(lhs) + ToNumber(rhs);
            return Stringify(lhs) + Stringify(rhs);
        }

        private static object? Subtract(object? lhs, object? rhs)
        {
            if (lhs is int li && rhs is int ri) return li - ri;
            double d = ToNumber(lhs) - ToNumber(rhs);
            return lhs is double || rhs is double ? d : (int)d;
        }

        /// <summary>Python semantics: <c>//</c> and <c>%</c> floor toward negative infinity,
        /// <c>/</c> is true division, <c>text * n</c> repeats. A zero divisor renders as
        /// nothing, the way every other expression the engine cannot evaluate does.</summary>
        private static object? Multiply(object? lhs, object? rhs, string op)
        {
            if (op == "*" && lhs is string text && rhs is int times)
                return times > 0 ? string.Concat(Enumerable.Repeat(text, times)) : string.Empty;
            if (op == "*" && lhs is IList<object> items && rhs is int count)
            {
                var repeated = new List<object>();
                for (int n = 0; n < count; n++) repeated.AddRange(items);
                return repeated;
            }
            if (lhs is int a && rhs is int b && op != "/")
            {
                if (op == "*") return a * b;
                if (b == 0) return null;
                int q = a / b, r = a % b;
                if (r != 0 && (r < 0) != (b < 0)) { q--; r += b; }
                return op == "//" ? q : r;
            }
            double x = ToNumber(lhs), y = ToNumber(rhs);
            if (op == "*") return x * y;
            if (y == 0) return null;
            return op switch
            {
                "/" => x / y,
                "//" => Math.Floor(x / y),
                _ => x - y * Math.Floor(x / y),
            };
        }

        /// <summary>
        /// Index of the LAST top-level binary operator among <paramref name="ops"/> (the
        /// last one, so that splitting there reads a chain left to right). Operators
        /// inside quotes or brackets are skipped; so is a sign with no operand before it
        /// (<c>a - -1</c>, <c>-a</c>), and the halves of <c>**</c>.
        /// </summary>
        private static int FindLastBinaryOp(string s, params string[] ops)
        {
            int depth = 0, found = -1;
            bool inSingle = false, inDouble = false;
            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i];
                if (c == '\\' && (inSingle || inDouble)) { i++; continue; }
                if (c == '\'' && !inDouble) { inSingle = !inSingle; continue; }
                if (c == '"' && !inSingle) { inDouble = !inDouble; continue; }
                if (inSingle || inDouble) continue;
                if (c == '(' || c == '[' || c == '{') { depth++; continue; }
                if (c == ')' || c == ']' || c == '}') { depth--; continue; }
                if (depth > 0) continue;
                foreach (string op in ops)
                {
                    if (string.CompareOrdinal(s, i, op, 0, op.Length) != 0) continue;
                    // `a // b`: the second `/` is part of the operator, not another one.
                    if (op == "/" && ((i + 1 < s.Length && s[i + 1] == '/') || (i > 0 && s[i - 1] == '/'))) break;
                    if (op == "*" && ((i + 1 < s.Length && s[i + 1] == '*') || (i > 0 && s[i - 1] == '*'))) break;
                    int p = i - 1;
                    while (p >= 0 && s[p] == ' ') p--;
                    if (p < 0) break;
                    char prev = s[p];
                    // An operand ends in a name, a number, a quote or a closing bracket.
                    if (!(char.IsLetterOrDigit(prev) || prev == '_' || prev == ')' || prev == ']'
                          || prev == '}' || prev == '\'' || prev == '"')) break;
                    found = i;
                    i += op.Length - 1;
                    break;
                }
            }
            return found;
        }


        private static object? EvalPrimary(string expr, Context ctx)
        {
            expr = expr.Trim();
            if (expr.Length == 0) return null;

            // Parenthesized expression
            if (expr[0] == '(' && FindClosing(expr, 0, '(', ')') == expr.Length - 1)
                return EvalExpr(expr.Substring(1, expr.Length - 2), ctx);

            // Apply filters: expr | filter
            var filters = SplitTopLevel(expr, "|");
            if (filters.Count > 1)
            {
                object? value = EvalPrimary(filters[0], ctx);
                for (int f = 1; f < filters.Count; f++) value = ApplyFilter(value, filters[f], ctx);
                return value;
            }

            // The Spark template appends a schema property to (p | tojson)[:-1].
            // Parenthesized values can be indexed just like a named variable.
            if (expr[0] == '(')
            {
                int close = FindClosing(expr, 0, '(', ')');
                string suffix = expr.Substring(close + 1).Trim();
                if (suffix.StartsWith('[') || suffix.StartsWith('.'))
                {
                    object? value = EvalExpr(expr.Substring(1, close - 1), ctx);
                    ctx.Push();
                    try
                    {
                        ctx.Set("__tensorsharp_parenthesized", value!);
                        return EvalAccessChain("__tensorsharp_parenthesized" + suffix, ctx);
                    }
                    finally { ctx.Pop(); }
                }
            }

            // String literal
            if ((expr[0] == '\'' && expr[expr.Length - 1] == '\'') ||
                (expr[0] == '"' && expr[expr.Length - 1] == '"'))
                return Unescape(expr.Substring(1, expr.Length - 2));

            // Integer literal
            if (int.TryParse(expr, NumberStyles.Integer, CultureInfo.InvariantCulture, out int ival))
                return ival;

            // Float literal
            if (expr.Contains('.') && double.TryParse(expr, NumberStyles.Float, CultureInfo.InvariantCulture, out double dval))
                return dval;

            // Boolean / None literals
            if (expr == "true" || expr == "True") return true;
            if (expr == "false" || expr == "False") return false;
            if (expr == "none" || expr == "None" || expr == "null") return null;

            // List literal [a, b, c]
            if (expr[0] == '[' && expr[expr.Length - 1] == ']')
            {
                string inner = expr.Substring(1, expr.Length - 2).Trim();
                if (inner.Length == 0) return new List<object>();
                var items = SplitArgs(inner);
                var list = new List<object>();
                foreach (var item in items) list.Add(EvalExpr(item, ctx)!);
                return list;
            }

            // Dict literal {k: v, ...}
            if (expr[0] == '{' && expr[expr.Length - 1] == '}')
            {
                string inner = expr.Substring(1, expr.Length - 2).Trim();
                var dict = new Dictionary<string, object>();
                if (inner.Length > 0)
                {
                    var items = SplitArgs(inner);
                    foreach (var item in items)
                    {
                        int colon = item.IndexOf(':');
                        if (colon > 0)
                        {
                            string k = item.Substring(0, colon).Trim().Trim('\'', '"');
                            string v = item.Substring(colon + 1).Trim();
                            dict[k] = EvalExpr(v, ctx)!;
                        }
                    }
                }
                return dict;
            }

            // namespace(k=v) constructor
            if (expr.StartsWith("namespace(") && expr.EndsWith(")"))
            {
                string inner = expr.Substring(10, expr.Length - 11);
                var dict = new Dictionary<string, object>();
                var args = SplitArgs(inner);
                foreach (var arg in args)
                {
                    int eq = arg.IndexOf('=');
                    if (eq > 0)
                    {
                        string k = arg.Substring(0, eq).Trim();
                        string v = arg.Substring(eq + 1).Trim();
                        dict[k] = EvalExpr(v, ctx)!;
                    }
                }
                return dict;
            }

            // raise_exception('...') renders nothing and the render goes on, as it always
            // has: several shipped templates raise on shapes TensorSharp renders on
            // purpose. What the template said is kept, so the caller can report it
            // (see Render(context, out raised)); before, a template that refused a
            // message dropped it without a word.
            if (expr.StartsWith("raise_exception("))
            {
                string inner = expr.EndsWith(")") ? expr.Substring(16, expr.Length - 17).Trim() : string.Empty;
                object? message = null;
                try { message = inner.Length > 0 ? EvalExpr(inner, ctx) : null; }
                catch (Exception) { message = inner; }
                ctx.Raised ??= new List<string>();
                ctx.Raised.Add(message?.ToString() ?? inner);
                return null;
            }

            // range(stop) / range(start, stop) / range(start, stop, step) function
            if (expr.StartsWith("range(") && expr.EndsWith(")"))
            {
                string inner = expr.Substring(6, expr.Length - 7).Trim();
                var rangeArgs = SplitArgs(inner);
                int start = 0, stop = 0, step = 1;
                if (rangeArgs.Count == 1)
                {
                    stop = (int)ToNumber(EvalExpr(rangeArgs[0], ctx));
                }
                else if (rangeArgs.Count >= 2)
                {
                    start = (int)ToNumber(EvalExpr(rangeArgs[0], ctx));
                    stop = (int)ToNumber(EvalExpr(rangeArgs[1], ctx));
                    if (rangeArgs.Count >= 3)
                        step = (int)ToNumber(EvalExpr(rangeArgs[2], ctx));
                }
                var list = new List<object>();
                if (step > 0)
                    for (int j = start; j < stop; j += step) list.Add(j);
                else if (step < 0)
                    for (int j = start; j > stop; j += step) list.Add(j);
                return list;
            }

            // strftime_now(format) function
            if (expr.StartsWith("strftime_now(") && expr.EndsWith(")"))
            {
                string inner = expr.Substring(13, expr.Length - 14).Trim();
                string fmt = Stringify(EvalExpr(inner, ctx));
                return ConvertStrftime(fmt);
            }

            // Variable access chain: var.attr['key'][idx].method(args)
            return EvalAccessChain(expr, ctx);
        }

        private static object? EvalAccessChain(string expr, Context ctx)
        {
            // Parse the root variable name
            int i = 0;
            int start = 0;

            // Find end of root identifier
            while (i < expr.Length && (char.IsLetterOrDigit(expr[i]) || expr[i] == '_'))
                i++;

            string rootName = expr.Substring(start, i);
            if (rootName.Length == 0) return null;

            object? current = ctx.Get(rootName);

            while (i < expr.Length)
            {
                if (expr[i] == '.')
                {
                    i++;
                    int attrStart = i;
                    while (i < expr.Length && (char.IsLetterOrDigit(expr[i]) || expr[i] == '_'))
                        i++;
                    string attr = expr.Substring(attrStart, i - attrStart);

                    // Method call: .method(args)
                    if (i < expr.Length && expr[i] == '(')
                    {
                        int close = FindClosing(expr, i, '(', ')');
                        string argsStr = expr.Substring(i + 1, close - i - 1).Trim();
                        i = close + 1;
                        current = CallMethod(current, attr, argsStr, ctx);
                    }
                    else
                    {
                        current = GetAttr(current, attr);
                    }
                }
                else if (expr[i] == '[')
                {
                    int close = FindClosing(expr, i, '[', ']');
                    string indexExpr = expr.Substring(i + 1, close - i - 1).Trim();
                    i = close + 1;

                    // Array slicing: [1:], [:2], [1:3]
                    int colonIdx = indexExpr.IndexOf(':');
                    if (colonIdx >= 0)
                    {
                        current = SliceCollection(current, indexExpr, ctx);
                    }
                    else
                    {
                        var key = EvalExpr(indexExpr, ctx);
                        current = GetItem(current, key);
                    }
                }
                else if (expr[i] == '(')
                {
                    int close = FindClosing(expr, i, '(', ')');
                    string callArgs = expr.Substring(i + 1, close - i - 1).Trim();
                    i = close + 1;

                    if (current is MacroNode mn)
                        current = CallMacro(mn, callArgs, ctx);
                }
                else
                {
                    break;
                }
            }

            return current;
        }

        #endregion

        #region Helpers

        /// <summary>The functions an expression can call, which a template may ask for before it does
        /// (<c>strftime_now('%Y-%m-%d') if strftime_now is defined</c>: without it Muse-Glimmer 1.5's prompt has no date).</summary>
        private static bool IsFunction(string name)
            => name is "strftime_now" or "raise_exception" or "range" or "namespace";

        private static bool EvalIsTest(string lhsExpr, string testName, Context ctx)
        {
            if (testName is "defined" or "undefined" && IsFunction(lhsExpr) && !ctx.IsDefined(lhsExpr))
                return testName == "defined";
            switch (testName)
            {
                case "defined":
                {
                    string root = ExtractRootVar(lhsExpr);
                    if (!ctx.IsDefined(root)) return false;
                    if (lhsExpr.Contains('.') || lhsExpr.Contains('['))
                    {
                        try { return EvalPrimary(lhsExpr, ctx) != null; }
                        catch { return false; }
                    }
                    return true;
                }
                case "undefined":
                {
                    string root = ExtractRootVar(lhsExpr);
                    if (!ctx.IsDefined(root)) return true;
                    if (lhsExpr.Contains('.') || lhsExpr.Contains('['))
                    {
                        try { return EvalPrimary(lhsExpr, ctx) == null; }
                        catch { return true; }
                    }
                    return false;
                }
                case "none":
                    return EvalPrimary(lhsExpr, ctx) == null;
                case "mapping":
                    return EvalPrimary(lhsExpr, ctx) is IDictionary<string, object>;
                case "string":
                    return EvalPrimary(lhsExpr, ctx) is string;
                case "boolean":
                    return EvalPrimary(lhsExpr, ctx) is bool;
                case "sequence":
                {
                    var val = EvalPrimary(lhsExpr, ctx);
                    return val is IList<object> || val is string;
                }
                case "number" or "integer" or "float":
                    return EvalPrimary(lhsExpr, ctx) is int or double;
                case "true":
                    return Truthy(EvalPrimary(lhsExpr, ctx));
                case "false":
                    return !Truthy(EvalPrimary(lhsExpr, ctx));
                case "iterable":
                {
                    var val = EvalPrimary(lhsExpr, ctx);
                    return val is IList<object> || val is IDictionary<string, object> || val is string;
                }
                default:
                    return false;
            }
        }

        private static string Stringify(object? val)
        {
            if (val == null) return "";
            if (val is bool b) return b ? "True" : "False";
            if (val is string s) return s;
            return Convert.ToString(val, CultureInfo.InvariantCulture) ?? "";
        }

        /// <summary>The <c>tojson</c> filter's text: Python <c>json.dumps</c> spacing
        /// (", " and ": "), which is what a GGUF template prints for a tool.
        /// Strings are quoted as HF's chat-template <c>tojson</c> quotes them
        /// (<c>json.dumps(..., ensure_ascii=False)</c>) and llama.cpp's Jinja engine
        /// prints them: only <c>"</c>, <c>\</c> and control characters are escaped.
        /// System.Text.Json's default encoder also escaped quotes, <c>&lt; &gt; &amp; ' +</c>
        /// and every non-ASCII character (<c>"</c>, <c>—</c>), so a tool whose
        /// description held any of them reached the model spelled differently from what
        /// it was trained on and from every other engine's prompt.</summary>
        internal static string ToJson(object? val)
        {
            if (val == null) return "null";
            if (val is bool b) return b ? "true" : "false";
            if (val is string s) return PythonJsonString(s);
            if (val is byte or sbyte or short or ushort or int or uint or long or ulong
                or float or double or decimal or System.Numerics.BigInteger)
                return ((IFormattable)val).ToString(null, CultureInfo.InvariantCulture);
            // Tool-history normalization retains JSON numbers beyond CLR decimal
            // range/precision. Their validated JSON spelling must remain numeric.
            if (val is System.Text.Json.JsonElement json)
                return json.GetRawText();
            if (val is IList<object> list)
            {
                var sb = new StringBuilder("[");
                for (int j = 0; j < list.Count; j++)
                {
                    if (j > 0) sb.Append(", ");
                    sb.Append(ToJson(list[j]));
                }
                sb.Append(']');
                return sb.ToString();
            }
            if (val is IDictionary<string, object> dict)
            {
                var sb = new StringBuilder("{");
                bool first = true;
                foreach (var kv in dict)
                {
                    if (!first) sb.Append(", ");
                    first = false;
                    sb.Append(PythonJsonString(kv.Key));
                    sb.Append(": ");
                    sb.Append(ToJson(kv.Value));
                }
                sb.Append('}');
                return sb.ToString();
            }
            return PythonJsonString(val.ToString() ?? string.Empty);
        }

        /// <summary>A JSON string literal as Python's <c>json.dumps(s, ensure_ascii=False)</c>
        /// writes it.</summary>
        internal static string PythonJsonString(string text)
        {
            var sb = new StringBuilder(text.Length + 2);
            sb.Append('"');
            foreach (char c in text)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    case '\b': sb.Append("\\b"); break;
                    case '\f': sb.Append("\\f"); break;
                    default:
                        if (c < 0x20)
                            sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                        else
                            sb.Append(c);
                        break;
                }
            }
            sb.Append('"');
            return sb.ToString();
        }

        private static bool Truthy(object? val)
        {
            if (val == null) return false;
            if (val is bool b) return b;
            if (val is string s) return s.Length > 0;
            if (val is int i) return i != 0;
            if (val is double d) return d != 0;
            if (val is IList<object> list) return list.Count > 0;
            if (val is IDictionary<string, object> dict) return dict.Count > 0;
            return true;
        }

        /// <summary>True for values `+` / `-` should treat as arithmetic rather
        /// than text. Deliberately excludes numeric-looking strings: Jinja2's `+`
        /// on a string is concatenation, not addition.</summary>
        private static bool IsNumber(object? val) => val is int || val is double || val is long || val is float;

        private static double ToNumber(object? val)
        {
            if (val is int i) return i;
            if (val is double d) return d;
            if (val is string s && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double r))
                return r;
            return 0;
        }

        private static bool Compare(object? lhs, object? rhs, string op)
        {
            if (op == "==") return Equals(lhs, rhs);
            if (op == "!=") return !Equals(lhs, rhs);
            double l = ToNumber(lhs), r = ToNumber(rhs);
            return op switch
            {
                "<" => l < r,
                ">" => l > r,
                "<=" => l <= r,
                ">=" => l >= r,
                _ => false
            };
        }

        private static new bool Equals(object? a, object? b)
        {
            if (a == null && b == null) return true;
            if (a == null || b == null) return false;
            if (a is string sa && b is string sb) return sa == sb;
            if (a is int ia && b is int ib) return ia == ib;
            if (a is bool ba && b is bool bb) return ba == bb;
            return a.ToString() == b.ToString();
        }

        private static bool ContainsValue(object? collection, object? needle)
        {
            if (collection is string s && needle is string sub)
                return s.Contains(sub);
            if (collection is IList<object> list)
            {
                foreach (var item in list)
                    if (Equals(item, needle)) return true;
                return false;
            }
            if (collection is IDictionary<string, object> dict && needle is string key)
                return dict.ContainsKey(key);
            return false;
        }

        private static object? GetAttr(object? obj, string attr)
        {
            if (obj is IDictionary<string, object> dict)
                return dict.TryGetValue(attr, out var v) ? v : null;
            return null;
        }

        private static object? GetItem(object? obj, object? key)
        {
            if (obj is IDictionary<string, object> dict && key is string sk)
                return dict.TryGetValue(sk, out var v) ? v : null;
            if (obj is IList<object> list && key is int idx)
            {
                if (idx < 0) idx += list.Count;
                return (idx >= 0 && idx < list.Count) ? list[idx] : null;
            }
            if (obj is string s && key is int si)
            {
                if (HasSurrogatePair(s))
                {
                    var points = CodePoints(s);
                    if (si < 0) si += points.Count;
                    return (si >= 0 && si < points.Count) ? points[si] : null;
                }
                if (si < 0) si += s.Length;
                return (si >= 0 && si < s.Length) ? s[si].ToString() : null;
            }
            return null;
        }

        // Jinja2 indexes, slices and measures strings by code point, as Python does.
        // An astral character such as an emoji is two UTF-16 chars here but one item.
        private static bool HasSurrogatePair(string s)
        {
            for (int i = 0; i + 1 < s.Length; i++)
            {
                if (char.IsHighSurrogate(s[i]) && char.IsLowSurrogate(s[i + 1]))
                    return true;
            }
            return false;
        }

        private static List<string> CodePoints(string s)
        {
            var points = new List<string>(s.Length);
            for (int i = 0; i < s.Length; i++)
            {
                if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]))
                {
                    points.Add(s.Substring(i, 2));
                    i++;
                }
                else
                {
                    points.Add(s[i].ToString());
                }
            }
            return points;
        }

        private static object? SliceCollection(object? obj, string sliceExpr, Context ctx)
        {
            // Handle step-based slicing like [::-1]
            var colonParts = sliceExpr.Split(':');
            string startStr = colonParts[0].Trim();
            string endStr = colonParts.Length > 1 ? colonParts[1].Trim() : "";
            string stepStr = colonParts.Length > 2 ? colonParts[2].Trim() : "";

            int step = stepStr.Length > 0 ? (int)ToNumber(EvalExpr(stepStr, ctx)) : 1;

            if (obj is IList<object> list)
            {
                int len = list.Count;
                if (step == -1 && startStr.Length == 0 && endStr.Length == 0)
                {
                    var reversed = new List<object>(list);
                    reversed.Reverse();
                    return reversed;
                }
                int s = startStr.Length > 0 ? (int)ToNumber(EvalExpr(startStr, ctx)) : 0;
                int e = endStr.Length > 0 ? (int)ToNumber(EvalExpr(endStr, ctx)) : len;
                if (s < 0) s += len;
                if (e < 0) e += len;
                s = Math.Max(0, Math.Min(s, len));
                e = Math.Max(s, Math.Min(e, len));
                var result = new List<object>();
                for (int i = s; i < e; i++) result.Add(list[i]);
                return result;
            }

            if (obj is string str)
            {
                if (HasSurrogatePair(str))
                {
                    var points = CodePoints(str);
                    if (step == -1 && startStr.Length == 0 && endStr.Length == 0)
                    {
                        points.Reverse();
                        return string.Concat(points);
                    }
                    int pointCount = points.Count;
                    int ps = startStr.Length > 0 ? (int)ToNumber(EvalExpr(startStr, ctx)) : 0;
                    int pe = endStr.Length > 0 ? (int)ToNumber(EvalExpr(endStr, ctx)) : pointCount;
                    if (ps < 0) ps += pointCount;
                    if (pe < 0) pe += pointCount;
                    ps = Math.Max(0, Math.Min(ps, pointCount));
                    pe = Math.Max(ps, Math.Min(pe, pointCount));
                    return string.Concat(points.GetRange(ps, pe - ps));
                }

                int len = str.Length;
                if (step == -1 && startStr.Length == 0 && endStr.Length == 0)
                {
                    char[] chars = str.ToCharArray();
                    Array.Reverse(chars);
                    return new string(chars);
                }
                int s = startStr.Length > 0 ? (int)ToNumber(EvalExpr(startStr, ctx)) : 0;
                int e = endStr.Length > 0 ? (int)ToNumber(EvalExpr(endStr, ctx)) : len;
                if (s < 0) s += len;
                if (e < 0) e += len;
                s = Math.Max(0, Math.Min(s, len));
                e = Math.Max(s, Math.Min(e, len));
                return str.Substring(s, e - s);
            }

            return null;
        }

        private static object? CallMethod(object? obj, string method, string argsStr, Context ctx)
        {
            switch (method)
            {
                case "get":
                {
                    var args = SplitArgs(argsStr);
                    if (args.Count == 0) return null;
                    var key = EvalExpr(args[0], ctx);
                    object? result = GetItem(obj, key);
                    if (result == null && args.Count > 1)
                        result = EvalExpr(args[1], ctx);
                    return result;
                }
                case "items":
                {
                    if (obj is IDictionary<string, object> dict)
                    {
                        var list = new List<object>();
                        foreach (var kv in dict)
                            list.Add(new KeyValuePair<string, object>(kv.Key, kv.Value));
                        return list;
                    }
                    return new List<object>();
                }
                case "strip" or "trim":
                    return obj is string s ? s.Trim() : obj;
                case "split":
                {
                    if (obj is string ss)
                    {
                        var parts = SplitArgs(argsStr);
                        string sep2 = parts.Count > 0 ? Stringify(EvalExpr(parts[0], ctx)) : " ";
                        var list = new List<object>();
                        foreach (string p in ss.Split(new[] { sep2 }, StringSplitOptions.None))
                            list.Add(p);
                        return list;
                    }
                    return obj;
                }
                case "upper":
                    return obj is string su ? su.ToUpperInvariant() : obj;
                case "lower":
                    return obj is string sl ? sl.ToLowerInvariant() : obj;
                case "startswith":
                {
                    var args = SplitArgs(argsStr);
                    if (args.Count > 0 && obj is string ss)
                        return ss.StartsWith(Stringify(EvalExpr(args[0], ctx)));
                    return false;
                }
                case "endswith":
                {
                    var args = SplitArgs(argsStr);
                    if (args.Count > 0 && obj is string se)
                        return se.EndsWith(Stringify(EvalExpr(args[0], ctx)));
                    return false;
                }
                case "append":
                {
                    if (obj is IList<object> list)
                    {
                        var args = SplitArgs(argsStr);
                        if (args.Count > 0) list.Add(EvalExpr(args[0], ctx)!);
                    }
                    return obj;
                }
                default:
                    return null;
            }
        }

        private static object? ApplyFilter(object? val, string filter, Context ctx)
        {
            // filter might have args: default('value')
            string filterName = filter;
            string? filterArgs = null;
            int paren = filter.IndexOf('(');
            if (paren > 0)
            {
                filterName = filter.Substring(0, paren).Trim();
                filterArgs = filter.Substring(paren + 1, filter.Length - paren - 2).Trim();
            }

            switch (filterName)
            {
                case "trim" or "strip":
                    return val is string s ? s.Trim() : val;
                case "length":
                    if (val is string sl) return HasSurrogatePair(sl) ? CodePoints(sl).Count : sl.Length;
                    if (val is IList<object> list) return list.Count;
                    if (val is IDictionary<string, object> dict) return dict.Count;
                    return 0;
                case "upper":
                    return val is string su ? su.ToUpperInvariant() : val;
                case "lower":
                    return val is string slo ? slo.ToLowerInvariant() : val;
                case "capitalize":
                    if (val is not string capitalized || capitalized.Length == 0) return val;
                    return char.ToUpperInvariant(capitalized[0]) + capitalized.Substring(1).ToLowerInvariant();
                case "first":
                    if (val is IList<object> fl && fl.Count > 0) return fl[0];
                    return null;
                case "last":
                    if (val is IList<object> ll && ll.Count > 0) return ll[ll.Count - 1];
                    return null;
                case "default" or "d":
                {
                    var args = filterArgs == null ? new List<string>() : SplitArgs(filterArgs);
                    bool useFalsyDefault = args.Count > 1 && Truthy(EvalExpr(args[1], ctx));
                    if (val == null || (val is string ds && ds.Length == 0) || (useFalsyDefault && !Truthy(val)))
                        return args.Count > 0 ? EvalExpr(args[0], ctx) : null;
                    return val;
                }
                case "replace":
                {
                    var args = filterArgs == null ? new List<string>() : SplitArgs(filterArgs);
                    if (args.Count < 2) return val;
                    string source = Stringify(val);
                    string oldValue = Stringify(EvalExpr(args[0], ctx));
                    string newValue = Stringify(EvalExpr(args[1], ctx));
                    int count = args.Count > 2 ? (int)ToNumber(EvalExpr(args[2], ctx)) : int.MaxValue;
                    if (count < 0) count = int.MaxValue;
                    if (oldValue.Length == 0)
                    {
                        var result = new StringBuilder();
                        for (int i = 0; i <= source.Length; i++)
                        {
                            if (count-- > 0) result.Append(newValue);
                            if (i < source.Length) result.Append(source[i]);
                        }
                        return result.ToString();
                    }
                    if (count == int.MaxValue) return source.Replace(oldValue, newValue, StringComparison.Ordinal);
                    var replaced = new StringBuilder();
                    int offset = 0, match;
                    while (count-- > 0 && (match = source.IndexOf(oldValue, offset, StringComparison.Ordinal)) >= 0)
                    {
                        replaced.Append(source, offset, match - offset).Append(newValue);
                        offset = match + oldValue.Length;
                    }
                    return replaced.Append(source, offset, source.Length - offset).ToString();
                }
                case "list":
                    return ToList(val);
                case "int":
                    return (int)ToNumber(val);
                case "string":
                    return Stringify(val);
                case "join":
                {
                    string sep = filterArgs != null ? Stringify(EvalExpr(filterArgs, ctx)) : "";
                    if (val is IList<object> jl)
                    {
                        var sb2 = new StringBuilder();
                        for (int j = 0; j < jl.Count; j++)
                        {
                            if (j > 0) sb2.Append(sep);
                            sb2.Append(Stringify(jl[j]));
                        }
                        return sb2.ToString();
                    }
                    return Stringify(val);
                }
                case "tojson" or "tojson(indent=2)" or "tojson()":
                    return ToJson(val);
                case "dictsort":
                {
                    if (val is IDictionary<string, object> dictSort)
                    {
                        var sorted = new List<KeyValuePair<string, object>>(dictSort);
                        sorted.Sort((a, b) => string.Compare(a.Key, b.Key, StringComparison.Ordinal));
                        var result = new List<object>();
                        foreach (var kv in sorted)
                            result.Add(kv);
                        return result;
                    }
                    return val;
                }
                case "safe":
                    return val;
                case "map":
                {
                    // map('filter_name') applies a named filter to each element.
                    if (val is IList<object> mapList && !string.IsNullOrEmpty(filterArgs))
                    {
                        string mapFilter = filterArgs.Trim().Trim('\'', '"');
                        var mapped = new List<object>();
                        foreach (var item in mapList)
                            mapped.Add(ApplyFilter(item, mapFilter, ctx)!);
                        return mapped;
                    }
                    return val;
                }
                case "selectattr" or "reject" or "rejectattr":
                    return val;
                default:
                    return val;
            }
        }

        private static List<object> ToList(object? val)
        {
            if (val is IList<object> list) return new List<object>(list);
            if (val is IDictionary<string, object> dict)
            {
                var result = new List<object>();
                foreach (var kv in dict)
                    result.Add(new KeyValuePair<string, object>(kv.Key, kv.Value));
                return result;
            }
            if (val is string s)
            {
                var result = new List<object>();
                foreach (char c in s) result.Add(c.ToString());
                return result;
            }
            return new List<object>();
        }

        private static string ExtractRootVar(string expr)
        {
            int dot = expr.IndexOf('.');
            int bracket = expr.IndexOf('[');
            int end = expr.Length;
            if (dot > 0) end = Math.Min(end, dot);
            if (bracket > 0) end = Math.Min(end, bracket);
            return expr.Substring(0, end).Trim();
        }

        private static string ConvertStrftime(string fmt)
        {
            var now = DateTime.Now;
            var sb = new StringBuilder();
            for (int i = 0; i < fmt.Length; i++)
            {
                if (fmt[i] == '%' && i + 1 < fmt.Length)
                {
                    i++;
                    sb.Append(fmt[i] switch
                    {
                        'Y' => now.ToString("yyyy", CultureInfo.InvariantCulture),
                        'm' => now.ToString("MM", CultureInfo.InvariantCulture),
                        'd' => now.ToString("dd", CultureInfo.InvariantCulture),
                        'H' => now.ToString("HH", CultureInfo.InvariantCulture),
                        'M' => now.ToString("mm", CultureInfo.InvariantCulture),
                        'S' => now.ToString("ss", CultureInfo.InvariantCulture),
                        'A' => now.ToString("dddd", CultureInfo.InvariantCulture),
                        'B' => now.ToString("MMMM", CultureInfo.InvariantCulture),
                        'b' => now.ToString("MMM", CultureInfo.InvariantCulture),
                        'a' => now.ToString("ddd", CultureInfo.InvariantCulture),
                        'p' => now.ToString("tt", CultureInfo.InvariantCulture),
                        'I' => now.ToString("hh", CultureInfo.InvariantCulture),
                        'j' => now.DayOfYear.ToString("D3"),
                        '%' => "%",
                        _ => "%" + fmt[i],
                    });
                }
                else
                {
                    sb.Append(fmt[i]);
                }
            }
            return sb.ToString();
        }

        private static string Unescape(string s)
        {
            if (!s.Contains('\\')) return s;
            var sb = new StringBuilder(s.Length);
            for (int i = 0; i < s.Length; i++)
            {
                if (s[i] == '\\' && i + 1 < s.Length)
                {
                    i++;
                    switch (s[i])
                    {
                        case 'n': sb.Append('\n'); break;
                        case 'r': sb.Append('\r'); break;
                        case 't': sb.Append('\t'); break;
                        case '\\': sb.Append('\\'); break;
                        case '\'': sb.Append('\''); break;
                        case '"': sb.Append('"'); break;
                        default: sb.Append('\\'); sb.Append(s[i]); break;
                    }
                }
                else
                {
                    sb.Append(s[i]);
                }
            }
            return sb.ToString();
        }

        private static int FindClosing(string s, int openPos, char open, char close)
        {
            int depth = 1;
            bool inSingle = false, inDouble = false;
            for (int i = openPos + 1; i < s.Length; i++)
            {
                char c = s[i];
                if (c == '\\' && (inSingle || inDouble)) { i++; continue; }
                if (c == '\'' && !inDouble) inSingle = !inSingle;
                else if (c == '"' && !inSingle) inDouble = !inDouble;
                else if (!inSingle && !inDouble)
                {
                    if (c == open) depth++;
                    else if (c == close && --depth == 0) return i;
                }
            }
            return s.Length - 1;
        }

        private static int FindTopLevelKeyword(string s, string kw)
        {
            int depth = 0;
            bool inSingle = false, inDouble = false;
            for (int i = 0; i <= s.Length - kw.Length; i++)
            {
                char c = s[i];
                if (c == '\\' && (inSingle || inDouble)) { i++; continue; }
                if (c == '\'' && !inDouble) { inSingle = !inSingle; continue; }
                if (c == '"' && !inSingle) { inDouble = !inDouble; continue; }
                if (inSingle || inDouble) continue;
                if (c == '(' || c == '[' || c == '{') { depth++; continue; }
                if (c == ')' || c == ']' || c == '}') { depth--; continue; }
                if (depth > 0) continue;
                if (s.Substring(i, kw.Length) == kw) return i;
            }
            return -1;
        }

        private static int FindTopLevelOp(string s, string op)
        {
            int depth = 0;
            bool inSingle = false, inDouble = false;
            for (int i = 0; i <= s.Length - op.Length; i++)
            {
                char c = s[i];
                if (c == '\\' && (inSingle || inDouble)) { i++; continue; }
                if (c == '\'' && !inDouble) { inSingle = !inSingle; continue; }
                if (c == '"' && !inSingle) { inDouble = !inDouble; continue; }
                if (inSingle || inDouble) continue;
                if (c == '(' || c == '[' || c == '{') { depth++; continue; }
                if (c == ')' || c == ']' || c == '}') { depth--; continue; }
                if (depth > 0) continue;
                if (s.Substring(i, op.Length) == op)
                    return i;
            }
            return -1;
        }

        private static List<string> SplitTopLevel(string s, string sep)
        {
            var result = new List<string>();
            int start = 0;
            while (true)
            {
                int idx = FindTopLevelKeyword(s.Substring(start), sep);
                if (idx < 0)
                {
                    result.Add(s.Substring(start).Trim());
                    break;
                }
                result.Add(s.Substring(start, idx).Trim());
                start += idx + sep.Length;
            }
            return result;
        }

        private static List<string> SplitArgs(string s)
        {
            var result = new List<string>();
            int start = 0;
            int depth = 0;
            bool inSingle = false, inDouble = false;

            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i];
                if (c == '\\' && (inSingle || inDouble)) { i++; continue; }
                if (c == '\'' && !inDouble) inSingle = !inSingle;
                else if (c == '"' && !inSingle) inDouble = !inDouble;
                else if (!inSingle && !inDouble)
                {
                    if (c == '(' || c == '[' || c == '{') depth++;
                    else if (c == ')' || c == ']' || c == '}') depth--;
                    else if (c == ',' && depth == 0)
                    {
                        result.Add(s.Substring(start, i - start).Trim());
                        start = i + 1;
                    }
                }
            }

            string last = s.Substring(start).Trim();
            if (last.Length > 0) result.Add(last);
            return result;
        }

        #endregion
    }
}

