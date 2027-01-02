// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A tool call is run by whoever gets it: a client, or the host's own tool loop. When the reply
// was cut off inside the call (its token budget ran out), or the call cannot be read, no route
// may return it with arguments and no loop may run it. Harmony and Muse ATEM calls end with the
// reply and GLM may leave its closing tag out, so from the text alone their parsers cannot tell
// half a call from a whole one: `shell` was returned with half of its command (GLM), with no
// arguments (Harmony, Inkling 2) or without the argument that was cut (Muse).
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Responses;
using TensorSharp.Server.Skills;

namespace InferenceWeb.Tests;

public sealed class CutOffToolCallTests : IDisposable
{
    private const string Half = "rm -rf /tmp/", Command = Half + "whole";
    private const string Schema = "{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}";

    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-cut-off-" + Guid.NewGuid().ToString("N"));
    private readonly string _model;

    public CutOffToolCallTests()
    {
        string skill = Path.Combine(_root, "skills", "notes");
        Directory.CreateDirectory(skill);
        File.WriteAllText(Path.Combine(skill, "SKILL.md"), "---\nname: notes\ndescription: reads notes\n---\n\nRead them.\n");
        _model = Path.Combine(_root, "probe.gguf");
        BackendFailureWarmupTests.WriteProbeGguf(_model);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch { /* best effort */ }
    }

    /// <summary>A family's call of <c>shell</c>: its text up to the command, the text that ends
    /// the call, and what would follow it in the same reply.</summary>
    private sealed record Form(string Architecture, string Open, string Close, string After = "")
    {
        public string Reply => Open + Command + Close;
    }

    private static Form Write(string form, string tool = "shell", string argument = "command") => form switch
    {
        "chatml-xml" => new("qwen35", $"<tool_call>\n<function={tool}>\n<parameter={argument}>\n", "\n</parameter>\n</function>\n</tool_call>", "\nMore te"),
        "chatml-invoke" => new("qwen4exp", $"<function_calls>\n<invoke name=\"{tool}\">\n<parameter name=\"{argument}\">", "</parameter>\n</invoke>\n</function_calls>", "\nMore te"),
        "chatml-json" => new("qwen35", $"<tool_call>\n{{\"name\": \"{tool}\", \"arguments\": {{\"{argument}\": \"", "\"}}\n</tool_call>", "\nMore te"),
        "python-list" => new("nemotron_h", $"<TOOLCALL>[{tool}({argument}=\"", "\")]</TOOLCALL>"),
        "gemma4" => new("gemma4", $"<|tool_call>call:{tool}{{{argument}:<|\"|>", "<|\"|>}<tool_call|>", "More te"),
        "glm" => new("glm-dsa", $"<tool_call>{tool}<arg_key>{argument}</arg_key><arg_value>", "</arg_value></tool_call>", "More te"),
        "harmony" => new("gptoss", $"<|channel|>commentary to=functions.{tool} <|constrain|>json<|message|>{{\"{argument}\":\"", "\"}",
            "<|call|><|start|>assistant<|channel|>final<|message|>More te"),
        "muse" => new("muse-glimmer", $" to={tool}<|message|><atem:function_calls><atem:invoke name=\"{tool}\"><atem:parameter name=\"{argument}\">",
            "</atem:parameter></atem:invoke></atem:function_calls>", "<|eom|><|start|>assistant to=user<|message|>More te"),
        "inkling2" => new("inkling2", $"<|message_model|>{tool}<|content_invoke_tool_json|>{{\"name\":\"{tool}\",\"args\":{{\"{argument}\":\"", "\"}}<|end_message|>"),
        "dsml" => new("deepseek41", $"<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"{tool}\">\n<｜DSML｜ parameter name=\"{argument}\" string=\"true\">",
            "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
        _ => throw new ArgumentOutOfRangeException(nameof(form)),
    };

    private static List<ToolFunction> Shell() => ToolFunction.ParseList("[{\"name\":\"shell\",\"parameters\":" + Schema + "}]");

    /// <summary>The reply as a route that does not stream reads it, or as a stream of it ends.</summary>
    private static (List<ToolCall> Calls, List<ToolCall> Unreadable) Read(string architecture, string text, string finish, bool streamed)
    {
        var calls = new List<ToolCall>();
        var unreadable = new List<ToolCall>();
        void Take(ParsedOutput result)
        {
            calls.AddRange(result.ToolCalls ?? []);
            unreadable.AddRange(result.UnreadableToolCalls ?? []);
        }
        if (streamed)
        {
            IOutputParser parser = OutputParserFactory.Create(architecture);
            parser.Init(false, Shell());
            foreach (char c in text)
                Take(parser.Add(c.ToString(), false));
            Take(FinishReasonMapper.EndReply(parser, finish));
        }
        else
        {
            var collector = new ChatStreamCollector();
            collector.Add(ChatStreamUpdate.Text(text));
            Take(collector.Resolve(architecture, false, Shell(), FinishReasonMapper.IsTruncated(finish)));
        }
        return (calls, unreadable);
    }

    // ---------------------------------------------------------------- every family

    /// <summary>
    /// JSON has an escape for half of a surrogate pair, a model may write it, and no text can hold one: the reader of the string threw, and
    /// the request failed with a part of its reply sent. It reads as an unknown character, in the JSON of a call as in a value that is JSON.
    /// </summary>
    [Theory]
    [InlineData("chatml-xml", true)]
    [InlineData("chatml-xml", false)]
    [InlineData("chatml-invoke", true)]
    [InlineData("chatml-json", true)]
    [InlineData("chatml-json-in-text", true)]
    [InlineData("gemma4", true)]
    [InlineData("glm", true)]
    [InlineData("glm", false)]
    [InlineData("harmony", true)]
    [InlineData("muse", true)]
    [InlineData("muse", false)]
    [InlineData("inkling2", true)]
    [InlineData("dsml", true)]
    [InlineData("minimax", true)]
    public void HalfOfASurrogatePairInACall_IsReadAsACharacter(string form, bool declared)
    {
        const string Ns = "]<]minimax[>[", Meant = "x\ufffd y";
        Form call = form switch
        {
            "minimax" => new("minimax-m3", $"{Ns}<tool_call>\n{Ns}<invoke name=\"shell\">{Ns}<command>", $"{Ns}</command>{Ns}</invoke>\n{Ns}</tool_call>"),
            // (OpenAI's form: the arguments are a text, which is JSON.)
            "chatml-json-in-text" => new("qwen35", "<tool_call>\n{\"name\": \"shell\", \"arguments\": \"{\\\"command\\\": \\\"", "\\\"}\"}\n</tool_call>"),
            _ => Write(form),
        };
        string written = form == "chatml-json-in-text" ? "x\\\\ud83d y" : "x\\ud83d y";
        bool isText = form is "chatml-json" or "chatml-json-in-text" or "harmony" or "inkling2";   // (the command is a text of the call's own JSON)
        string reply = call.Open.Replace("string=\"true\"", "string=\"false\"").Replace("<|\"|>", "")
            + (isText ? written : "{\"to\": \"" + written + "\"}") + call.Close.Replace("<|\"|>", "");
        string schema = declared ? Schema.Replace("\"string\"", "\"object\"") : "{\"type\":\"object\",\"properties\":{}}";
        List<ToolFunction> tools = isText ? Shell() : ToolFunction.ParseList("[{\"name\":\"shell\",\"parameters\":" + schema + "}]");
        IOutputParser parser = OutputParserFactory.Create(call.Architecture);
        parser.Init(false, tools);
        List<ToolCall> calls = [.. parser.Add(reply, false).ToolCalls ?? [], .. FinishReasonMapper.EndReply(parser, "eos").ToolCalls ?? []];
        object? command = Assert.Single(calls).Arguments["command"];
        Assert.Equal(Meant, isText ? command : JsonSerializer.SerializeToElement(command).GetProperty("to").GetString());
    }

    [Theory]
    [InlineData("chatml-xml")]
    [InlineData("chatml-invoke")]
    [InlineData("chatml-json")]
    [InlineData("python-list")]
    [InlineData("gemma4")]
    [InlineData("glm")]
    [InlineData("harmony")]
    [InlineData("muse")]
    [InlineData("inkling2")]
    [InlineData("dsml")]
    public void WhereverTheBudgetEndsTheReply_NoPartOfACallIsReturned(string form)
    {
        Form call = Write(form);
        foreach (bool streamed in new[] { false, true })
        {
            // The model finished: the call, whole.
            Assert.Equal(Command, Assert.Single(Read(call.Architecture, call.Reply, "eos", streamed).Calls).Arguments["command"]);

            // The budget ended the reply after any of its characters but the last.
            for (int length = 0; length < call.Reply.Length; length++)
            {
                (List<ToolCall> calls, List<ToolCall> unreadable) = Read(call.Architecture, call.Reply[..length], "max_tokens", streamed);
                // A DSML invoke is closed before its block is: that call is whole.
                bool closed = form == "dsml" && call.Reply[..length].Contains("</｜DSML｜ invoke>", StringComparison.Ordinal);
                Assert.True(calls.Count == (closed ? 1 : 0), $"{form} cut after {length}: {calls.Count} call(s), streamed={streamed}");
                Assert.All(calls, c => Assert.Equal(Command, c.Arguments["command"]));
                Assert.Empty(unreadable);
            }

            // A call that was closed before the cut stays.
            if (call.After.Length > 0)
                Assert.Equal(Command, Assert.Single(Read(call.Architecture, call.Reply + call.After, "max_tokens", streamed).Calls).Arguments["command"]);
        }
    }

    [Theory]
    [InlineData("chatml-xml", false)]
    [InlineData("chatml-invoke", false)]
    [InlineData("chatml-json", false)]
    [InlineData("python-list", false)]
    [InlineData("gemma4", false)]
    [InlineData("glm", true)]
    [InlineData("harmony", true)]
    [InlineData("muse", true)]
    [InlineData("inkling2", true)]
    [InlineData("dsml", false)]
    public void ACallTheModelLeftUnfinishedIsUnreadable_NotACallWithoutItsArgument(string form, bool saysWhy)
    {
        Form call = Write(form);
        foreach (bool streamed in new[] { false, true })
        {
            (List<ToolCall> calls, List<ToolCall> unreadable) = Read(call.Architecture, call.Open + Half, "eos", streamed);
            Assert.Empty(calls);
            if (!saysWhy)
                continue;
            ToolCall why = Assert.Single(unreadable);
            Assert.Equal("shell", why.Name);
            Assert.Empty(why.Arguments);
            Assert.StartsWith("The call to shell could not be read, so it was not run: ", why.ParseError);
        }
    }

    [Theory]
    [InlineData("gptoss", "<|channel|>commentary to=functions.shell <|constrain|>json<|message|>{\"command\": rm -rf /tmp/whole}<|call|>")]
    [InlineData("gptoss", "<|channel|>commentary to=functions.shell <|constrain|>json<|message|>[\"rm -rf /tmp/whole\"]<|call|>")]
    [InlineData("inkling2", "<|message_model|>shell<|content_invoke_tool_json|>{\"name\":\"shell\",\"args\":\"rm -rf /tmp/whole\"}<|end_message|>")]
    [InlineData("glm-dsa", "<tool_call>shell<arg_key>command</arg_key></tool_call>")]
    [InlineData("muse-glimmer", " to=shell<|message|><atem:function_calls><atem:invoke name=\"shell\"><atem:parameter name=\"command\">rm -rf /tmp/whole</atem:invoke></atem:function_calls><|eot|>")]
    public void AClosedCallWhoseArgumentsCannotBeReadIsUnreadable(string architecture, string reply)
    {
        // Also when the budget ends the reply after it: the call itself was finished.
        foreach (string finish in new[] { "eos", "max_tokens" })
            foreach (bool streamed in new[] { false, true })
            {
                (List<ToolCall> calls, List<ToolCall> unreadable) = Read(architecture, reply, finish, streamed);
                Assert.Empty(calls);
                Assert.Equal("shell", Assert.Single(unreadable).Name);
            }
    }

    [Theory]
    [InlineData("glm-dsa", "<tool_call>shell</tool_call>")]
    [InlineData("glm-dsa", "<tool_call>shell")]
    [InlineData("gptoss", "<|channel|>commentary to=functions.shell <|constrain|>json<|message|>{}")]
    [InlineData("muse-glimmer", " to=shell<|message|><atem:function_calls><atem:invoke name=\"shell\"></atem:invoke></atem:function_calls>")]
    [InlineData("inkling2", "<|message_model|>shell<|content_invoke_tool_json|>{\"name\":\"shell\",\"args\":{}}<|end_message|>")]
    public void ACallThatHasNoArgumentsIsStillACall(string architecture, string reply)
    {
        foreach (bool streamed in new[] { false, true })
            Assert.Empty(Assert.Single(Read(architecture, reply, "eos", streamed).Calls).Arguments);
    }

    [Fact]
    public void GlmsClosingTagEndsAValueThatLacksItsOwn()
        => Assert.Equal(Command, Assert.Single(Read("glm-dsa",
            "<tool_call>shell<arg_key>command</arg_key><arg_value>" + Command + "</tool_call>", "eos", streamed: false).Calls).Arguments["command"]);

    [Fact]
    public void ATurnStoppedForItsReasoningKeepsTheReasonItsCallCouldNotBeRead()
    {
        // The pipeline reports "thinking_budget" for a turn the model ended itself with
        // reasoning and no answer: one that ended on an unreadable call is among them, and the
        // host's loop answers that call.
        IOutputParser parser = OutputParserFactory.Create("gptoss");
        parser.Init(true, Shell());
        parser.Add("<|channel|>analysis<|message|>Clean up.<|end|><|start|>assistant" + Write("harmony").Open + Half, false);
        Assert.Equal("shell", Assert.Single(FinishReasonMapper.EndReply(parser, "thinking_budget").UnreadableToolCalls!).Name);
    }

    [Fact]
    public void TheTranscriptRecordsNoCallTheClientWasNotSent()
    {
        // After its value the call looks whole; that the reply was cut off is what tells.
        string cut = "<tool_call>shell<arg_key>command</arg_key><arg_value>" + Command + "</arg_value>";
        Assert.Single(ChatGenerationPipeline.BuildEmittedTurn("glm-dsa", cut, false, Shell(), null, cancelled: false).ToolCalls!);
        Assert.Null(ChatGenerationPipeline.BuildEmittedTurn("glm-dsa", cut, false, Shell(), null, cancelled: false, replyWasCut: true).ToolCalls);
    }

    // ---------------------------------------------------------------- the host's own tools

    /// <summary>Such a call is not run, and the model is told so and goes on.</summary>
    [Theory]
    [InlineData("chatml-xml")]
    [InlineData("chatml-invoke")]
    [InlineData("chatml-json")]
    [InlineData("python-list")]
    [InlineData("gemma4")]
    [InlineData("glm")]
    [InlineData("harmony")]
    [InlineData("muse")]
    [InlineData("inkling2")]
    [InlineData("dsml")]
    public async Task TheHostsLoopDoesNotRunACallTheBudgetCutOff_AndTellsTheModel(string form)
    {
        // (An invoke block is a call only of a tool that is declared, and the loop declares this one.)
        Form call = Write(form, SkillTools.ReadToolName, "skill");
        string closedValue = form switch
        {
            "glm" => call.Open + "notes</arg_value>",
            "harmony" => call.Open + "notes\"}",
            "muse" => call.Open + "notes</atem:parameter>",
            "inkling2" or "chatml-json" => call.Open + "notes\"",
            "python-list" => call.Open + "notes\")",
            "gemma4" => call.Open + "notes<|\"|>",
            "dsml" => call.Open + "notes</｜DSML｜ parameter>",
            _ => call.Open + "notes" + call.Close[..^3],
        };

        // Half of the name, and the whole name in a call that was not closed.
        foreach (string cut in new[] { call.Open + "not", closedValue })
        {
            Outcome turn = await Turn(call.Architecture, null, (cut, "max_tokens"), (Done(form), "eos"));
            Assert.Equal(2, turn.Prompts.Count);
            string told = turn.Prompts[1][^1].Content;
            Assert.Contains($"Error: this call to {SkillTools.ReadToolName} was not run, and nothing of it has been saved: your reply reached its limit of 20 tokens before the "
                + "call was complete.", told);
            Assert.DoesNotContain(turn.Prompts[1], m => m.Content?.Contains("Read them.", StringComparison.Ordinal) == true);
            Assert.Equal("Done.", turn.Shown);
        }

        // The same call, finished by the model, is run, also when the limit came right after it.
        foreach (string finish in form is "harmony" or "muse" ? new[] { "eos" } : new[] { "eos", "max_tokens" })
        {
            Outcome whole = await Turn(call.Architecture, null, (call.Open + "notes" + call.Close, finish), (Done(form), "eos"));
            Assert.Equal(2, whole.Prompts.Count);
            Assert.Contains("Read them.", whole.Prompts[1][^1].Content);
            Assert.DoesNotContain(whole.Prompts[1], m => m.Content?.Contains("was not run", StringComparison.Ordinal) == true);
        }
    }

    /// <summary>The model that was to make a page thought for 3,000 tokens, had 1,000 left for the file, and the turn ended in it without a word: the user was told that
    /// the page was done. Now it is told, two times in a row, and the third time the user is.</summary>
    [Fact]
    public async Task AModelThatIsCutOffInItsCallsAgainAndAgain_EndsTheTurnWithWhatHasHappened()
    {
        Form call = Write("chatml-xml", "write_file", "content");
        (string, string) cut = (call.Open + "<html>", "max_tokens"), whole = (Write("chatml-xml", SkillTools.ReadToolName, "skill").Open + "notes" + call.Close, "eos");

        Outcome turn = await Turn("qwen35", null, cut, cut, ("I write it." + cut.Item1, cut.Item2), (Done(""), "eos"));
        Assert.Equal(3, turn.Prompts.Count);
        Assert.Equal("I write it.\n\n_(The reply reached its limit of 20 tokens while the call to write_file was still being written. Nothing of that call was run or saved. Ask for it "
            + "in smaller parts, or allow longer replies.)_", turn.Shown);
        Assert.Equal("max_tokens", turn.Done.FinishReason);

        // A call that could be run begins the count anew, and in the last round that the turn may have nothing can be made good.
        Assert.Equal(7, (await Turn("qwen35", null, cut, cut, whole, cut, cut, whole, (Done(""), "eos"))).Prompts.Count);
        Outcome last = await Turn("qwen35", null, rounds: 1, cut, cut);
        Assert.Equal(2, last.Prompts.Count);
        Assert.Contains("the limit on tool calls for this turn has been reached", last.Prompts[1][^1].Content);
        Assert.StartsWith("_(The reply reached its limit of 20 tokens while the call to write_file was still being written.", last.Shown);
    }

    /// <summary>A call that had no room after a long thought fits without it, and one that is long itself goes in parts.</summary>
    [Fact]
    public void WhatTheModelIsToldOfACallThatWasCutOffDependsOnWhereItsTokensWent()
    {
        static string Told(int thinking, bool shell) => SkillChatLoop.DescribeCutCall("write_file", new(string.Empty, true, 10, 4096, 5, 0, 0, 0, "max_tokens") { ReasoningTokens = thinking }, shell);
        const string Cut = "Error: this call to write_file was not run, and nothing of it has been saved: your reply reached its limit of 4096 tokens";

        Assert.Equal(Cut + ", 3098 of them for thinking, before the call was complete. Make the whole call again now, with hardly any thinking before it, so that there is room for it.",
            Told(3098, shell: true));
        Assert.Equal(Cut + ", 200 of them for thinking, before the call was complete. Go on in smaller steps: of a long file write the beginning first, and add the rest with further "
            + "calls (in the shell: cat >> FILE <<'EOF').", Told(200, shell: true));
        Assert.Equal(Cut + " before the call was complete. Go on in smaller steps: of a long file write the beginning first, and add the rest with further calls.", Told(0, shell: false));
    }

    /// <summary>What looked like a call and was none, and a call that was whole, are not what the reply was cut off in.</summary>
    [Fact]
    public async Task OnlyTheCallThatTheReplyEndedInCounts()
    {
        Form read = Write("chatml-xml", SkillTools.ReadToolName, "skill");
        Outcome answer = await Turn("qwen35", null, (read.Open + "notes" + read.Close + "\nI read", "max_tokens"), ("They say: read", "max_tokens"), (Done(""), "eos"));
        Assert.Equal((2, "\nI readThey say: read"), (answer.Prompts.Count, answer.Shown));
        Assert.Contains("Read them.", answer.Prompts[1][^1].Content);

        // A block of several calls gives them out at its end: those that were whole are run, and the model is told of the one that was not.
        string calls = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"skills_read\">\n<｜DSML｜ parameter name=\"skill\" string=\"true\">notes</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n";
        Outcome whole = await Turn("deepseek41", null, (calls, "max_tokens"), (Done(""), "eos"));
        Assert.Equal(new[] { "Read them." }, Results(whole.Prompts[1]));
        Outcome half = await Turn("deepseek41", null, (calls + "<｜DSML｜ invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"content\" string=\"true\"><ht", "max_tokens"), (Done(""), "eos"));
        Assert.Equal(new[] { "this call to write_file was not run", "Read them." }, Results(half.Prompts[1]));

        static IEnumerable<string> Results(List<ChatMessage> prompt) => prompt.Where(m => m.Role == "tool").Select(
            m => new[] { "Read them.", "this call to write_file was not run" }.Single(what => m.Content.Contains(what, StringComparison.Ordinal)));
    }

    /// <summary>What was whole before the call that was cut off is run, and the model is told of both.</summary>
    [Fact]
    public async Task TheCallsBeforeTheOneThatWasCutOffAreRun()
    {
        Form read = Write("chatml-xml", SkillTools.ReadToolName, "skill"), write = Write("chatml-xml", "write_file", "content");
        Outcome turn = await Turn("qwen35", null, (read.Open + "notes" + read.Close + "\n" + write.Open + "<html>", "max_tokens"), (Done(""), "eos"));
        Assert.Equal(2, turn.Prompts.Count);
        Assert.Contains(turn.Prompts[1], m => m.Content.Contains("this call to write_file was not run", StringComparison.Ordinal));
        Assert.Contains(turn.Prompts[1], m => m.Content.Contains("Read them.", StringComparison.Ordinal));

        // (Nothing was open when the limit came: the answer was cut, and the page says so of itself.)
        Assert.Equal(2, (await Turn("qwen35", null, (read.Open + "notes" + read.Close + "\nAnd n", "max_tokens"), (Done(""), "eos"))).Prompts.Count);
        Outcome answer = await Turn("qwen35", null, ("The notes say that", "max_tokens"), (Done(""), "eos"));
        Assert.Equal((1, "The notes say that"), (answer.Prompts.Count, answer.Shown));
    }

    /// <summary>A client runs its own tools: it is told that the reply was cut, and decides.</summary>
    [Fact]
    public async Task ACallOfAClientsToolThatWasCutOffIsTheClientsMatter()
    {
        Outcome turn = await Turn("qwen35", Shell(), (Write("chatml-xml").Open + Half, "max_tokens"), (Done(""), "eos"));
        Assert.Equal((1, "", "max_tokens"), (turn.Prompts.Count, turn.Shown, turn.Done.FinishReason));
    }

    [Theory]
    [InlineData("glm")]
    [InlineData("harmony")]
    [InlineData("muse")]
    public async Task TheHostsLoopTellsTheModelWhyItsCallWasNotRun(string form)
    {
        Form call = Write(form, "read_file", "path");
        List<List<ChatMessage>> prompts = await Loop(call.Architecture, (call.Open + "not", "eos"), (Done(form), "eos"));
        Assert.Equal(2, prompts.Count);
        Assert.Contains(prompts[1], m => m.Content?.Contains("The call to read_file could not be read, so it was not run", StringComparison.Ordinal) == true);
    }

    /// <summary>A plain answer as the family writes it.</summary>
    private static string Done(string form) => form switch
    {
        "harmony" => "<|channel|>final<|message|>Done.",
        "muse" => " to=user<|message|>Done.",
        _ => "Done.",
    };

    /// <summary>The prompts the skills loop generated from, over canned rounds.</summary>
    private async Task<List<List<ChatMessage>>> Loop(string architecture, params (string Text, string Finish)[] rounds)
        => (await Turn(architecture, null, rounds)).Prompts;

    /// <summary>What a turn of the loop came to: the prompts it generated from, the answer that was shown, and its last update.</summary>
    private sealed record Outcome(List<List<ChatMessage>> Prompts, string Shown, ChatStreamUpdate Done);

    private Task<Outcome> Turn(string architecture, List<ToolFunction> clientTools, params (string Text, string Finish)[] replies)
        => Turn(architecture, clientTools, rounds: 8, replies);

    private async Task<Outcome> Turn(string architecture, List<ToolFunction> clientTools, int rounds, params (string Text, string Finish)[] replies)
    {
        string skills = Path.Combine(_root, "skills");
        SkillRequestPlan plan = SkillRequestPlan.Create(
            new SkillRegistry(new SkillRegistryOptions { Roots = new[] { skills } }), new[] { "notes" }, false, clientTools, architecture,
            contextTokens: 32768, ServerOptionsBuilder.Build(new[] { "--model", "x.gguf", "--skills-dir", skills, "--skills-max-rounds", $"{rounds}" }, skills), out _);
        var prompts = new List<List<ChatMessage>>();

        async IAsyncEnumerable<ChatStreamUpdate> Generate(
            List<ChatMessage> messages, List<ToolFunction> tools, [EnumeratorCancellation] CancellationToken ct)
        {
            (string text, string finish) = replies[Math.Min(prompts.Count, replies.Length - 1)];
            prompts.Add(new List<ChatMessage>(messages));
            foreach (char c in text)
            {
                ct.ThrowIfCancellationRequested();
                yield return ChatStreamUpdate.Text(c.ToString());
                await Task.Yield();
            }
            yield return new ChatStreamUpdate(string.Empty, true, 10, 20, 5, 0, 0, 0, finish);
        }

        var shown = new StringBuilder();
        ChatStreamUpdate done = default;
        await foreach (ChatStreamUpdate update in SkillChatLoop.RunAsync(
            architecture, new List<ChatMessage> { new() { Role = "user", Content = "What do the notes say?" } },
            plan, false, Generate, logger: null, CancellationToken.None))
        {
            if (update.Done) done = update;
            else shown.Append(update.Piece);
        }
        return new Outcome(prompts, shown.ToString(), done);
    }

    // ---------------------------------------------------------------- every route

    public static IEnumerable<object[]> FamiliesAndRoutes() =>
        from form in new[] { "chatml-xml", "chatml-invoke", "gemma4", "glm", "harmony", "muse" }
        from route in new[] { "chat", "responses", "messages", "ollama" }
        from stream in new[] { false, true }
        select new object[] { form, route, stream };

    [Theory]
    [MemberData(nameof(FamiliesAndRoutes))]
    public async Task ARouteReturnsAWholeCallOrNoneAClientCouldRun(string form, string route, bool stream)
    {
        Form call = Write(form);

        string whole = await Send(route, stream, call.Architecture, call.Reply, budget: 400);
        using (JsonDocument arguments = JsonDocument.Parse(Assert.Single(Runnable(route, stream, whole))))
            Assert.Equal(Command, arguments.RootElement.GetProperty("command").GetString());

        string cut = await Send(route, stream, call.Architecture, call.Reply, budget: call.Open.Length + Half.Length);
        Assert.Empty(Runnable(route, stream, cut));
        Assert.Contains(route switch
        {
            "chat" => "\"finish_reason\":\"length\"",
            "responses" => "\"reason\":\"max_output_tokens\"",
            "messages" => "\"stop_reason\":\"max_tokens\"",
            _ => "\"done_reason\":\"length\"",
        }, cut);

        string unreadable = await Send(route, stream, call.Architecture, call.Open + Half, budget: 400);
        Assert.Empty(Runnable(route, stream, unreadable));
    }

    // ---------------------------------------------------------------- a turn the model would end inside its call

    public static IEnumerable<object[]> XmlFamiliesAndRoutes() =>
        from architecture in new[] { "qwen4exp", "lfm3" }
        from route in new[] { "chat", "responses", "messages", "ollama" }
        from stream in new[] { false, true }
        select new object[] { architecture, route, stream };

    /// <summary>Qwen4 ends some turns inside its call: it writes <c>&lt;/function</c> and then the end of the turn, where the
    /// <c>&gt;</c> that was due is its second choice, and the client got no call. The grammar of the request's tools takes
    /// over where the model opens a call, and the end of the turn is no choice until the call is closed.</summary>
    [Theory]
    [MemberData(nameof(XmlFamiliesAndRoutes))]
    public async Task ACallTheModelWouldBreakOffIsClosed(string architecture, string route, bool stream)
    {
        const string Before = "I will clean up.\n";
        string reply = Before + Write("chatml-xml").Reply;
        int unfinished = reply.IndexOf("</function>", StringComparison.Ordinal) + "</function".Length, opened = Before.Length + "<tool_call>".Length;
        foreach (Func<int, bool> stops in new Func<int, bool>[] { at => at == unfinished, at => at >= opened })
        {
            string body = await Send(route, stream, architecture, reply, budget: 400, stops);
            using JsonDocument arguments = JsonDocument.Parse(Assert.Single(Runnable(route, stream, body)));
            Assert.Equal(Command, arguments.RootElement.GetProperty("command").GetString());
        }
        // A budget that ends inside the call still cuts it off, and a turn that ends before a call is a turn without one.
        Assert.Empty(Runnable(route, stream, await Send(route, stream, architecture, reply, budget: unfinished, at => at == unfinished)));
        Assert.Empty(Runnable(route, stream, await Send(route, stream, architecture, reply, budget: 400, at => at == Before.Length)));
    }

    /// <summary>The arguments of every call in the response that parse, so that a client could run it.</summary>
    private static List<string> Runnable(string route, bool stream, string body)
    {
        List<JsonElement> parts = body.Split('\n')
            .Select(l => l.StartsWith("data: ", StringComparison.Ordinal) ? l["data: ".Length..] : l)
            .Where(l => l.StartsWith('{')).Select(l => JsonDocument.Parse(l).RootElement).ToList();
        var texts = new SortedDictionary<int, string>();
        void Take(int index, string? text) => texts[index] = texts.GetValueOrDefault(index) + text;
        static IEnumerable<JsonElement> Items(JsonElement parent, string name)
            => parent.TryGetProperty(name, out JsonElement items) && items.ValueKind == JsonValueKind.Array
                ? items.EnumerateArray().ToList() : new List<JsonElement>();

        switch (route)
        {
            case "chat":
                foreach (JsonElement choice in parts.SelectMany(p => Items(p, "choices")))
                {
                    int position = 0;
                    foreach (JsonElement call in Items(choice.GetProperty(stream ? "delta" : "message"), "tool_calls"))
                        Take(stream ? call.GetProperty("index").GetInt32() : position++, call.GetProperty("function").GetProperty("arguments").GetString());
                }
                break;
            case "responses":
                JsonElement response = stream
                    ? parts.Last(p => p.GetProperty("type").GetString() == "response.completed").GetProperty("response")
                    : Assert.Single(parts);
                foreach (JsonElement item in Items(response, "output").Where(o => o.GetProperty("type").GetString() == "function_call"))
                    Take(texts.Count, item.GetProperty("arguments").GetString());
                break;
            case "messages" when stream:
                foreach (JsonElement e in parts.Where(p => p.GetProperty("type").GetString() == "content_block_delta"
                    && p.GetProperty("delta").GetProperty("type").GetString() == "input_json_delta"))
                    Take(e.GetProperty("index").GetInt32(), e.GetProperty("delta").GetProperty("partial_json").GetString());
                break;
            case "messages":
                foreach (JsonElement block in Items(Assert.Single(parts), "content").Where(b => b.GetProperty("type").GetString() == "tool_use"))
                    Take(texts.Count, block.GetProperty("input").GetRawText());
                break;
            default:
                foreach (JsonElement call in parts.Where(p => p.TryGetProperty("message", out _)).SelectMany(p => Items(p.GetProperty("message"), "tool_calls")))
                    Take(texts.Count, call.GetProperty("function").GetProperty("arguments").GetRawText());
                break;
        }
        return texts.Values.Where(IsJsonObject).ToList();
    }

    private static bool IsJsonObject(string text)
    {
        try
        {
            using JsonDocument doc = JsonDocument.Parse(text);
            return doc.RootElement.ValueKind == JsonValueKind.Object;
        }
        catch (JsonException) { return false; }
    }

    private async Task<string> Send(string route, bool stream, string architecture, string reply, int budget, Func<int, bool>? stops = null)
    {
        const string User = "{\"role\":\"user\",\"content\":\"Clean up.\"}";
        const string Function = "\"name\":\"shell\",\"description\":\"Run a command.\",\"parameters\":" + Schema;
        string common = "{\"model\":\"probe\",\"multi_agent\":false,\"stream\":" + (stream ? "true" : "false") + ",";
        string request = common + route switch
        {
            "chat" => "\"max_tokens\":" + budget + ",\"messages\":[" + User + "],\"tools\":[{\"type\":\"function\",\"function\":{" + Function + "}}]}",
            "responses" => "\"max_output_tokens\":" + budget + ",\"input\":\"Clean up.\",\"tools\":[{\"type\":\"function\"," + Function + "}]}",
            "messages" => "\"max_tokens\":" + budget + ",\"messages\":[" + User
                + "],\"tools\":[{\"name\":\"shell\",\"description\":\"Run a command.\",\"input_schema\":" + Schema + "}]}",
            _ => "\"options\":{\"num_predict\":" + budget + "},\"messages\":[" + User + "],\"tools\":[{\"type\":\"function\",\"function\":{" + Function + "}}]}",
        };

        var context = new DefaultHttpContext();
        context.Request.Body = new MemoryStream(Encoding.UTF8.GetBytes(request));
        context.Request.ContentType = "application/json";
        context.Response.Body = new MemoryStream();
        ServerHostingOptions options = ServerOptionsBuilder.Build(
            new[] { "--model", _model, "--backend", "cpu", "--max-tokens", "400", "--no-skills" }, _root);
        var uploads = new UploadStoragePolicy(Path.Combine(_root, "uploads"));
        var registry = new SkillRegistry(new SkillRegistryOptions { Roots = Array.Empty<string>() });
        var workspaces = new SessionWorkspaceManager(Path.Combine(_root, "workspaces"));
        using (var service = new ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => new ReplyModel(path, architecture, reply, stops)))
        {
            service.EngineHost.SchedulerConfigOverride = new SchedulerConfig
            {
                BlockSize = 16, NumBlocks = 2_048, MaxNumRunningSequences = 2,
                MaxNumBatchedTokens = 4_096, MaxPrefillChunkSize = 4_096, SoloPrefillChunkSize = 4_096,
                EnablePrefixCaching = false, Speculation = SpeculationOptions.Disabled,
            };
            service.LoadModel(_model, null, options.DefaultBackend);
            NullLoggerFactory logs = NullLoggerFactory.Instance;
            switch (route)
            {
                case "chat":
                    await new OpenAIChatAdapter(service, options, uploads, registry, null, workspaces, logs).ChatCompletionsAsync(context);
                    break;
                case "responses":
                    using (var store = new InMemoryResponsesStore())
                        await new OpenAIResponsesAdapter(service, options, uploads, registry, null, workspaces, logs, store).CreateResponseAsync(context);
                    break;
                case "messages":
                    await new AnthropicMessagesAdapter(service, options, uploads, registry, null, workspaces, logs).MessagesAsync(context);
                    break;
                default:
                    await new OllamaAdapter(service, options, uploads, registry, null, workspaces, logs).ChatAsync(context);
                    break;
            }
        }
        context.Response.Body.Position = 0;
        string body = await new StreamReader(context.Response.Body).ReadToEndAsync();
        Assert.True(context.Response.StatusCode == 200, $"{route}: HTTP {context.Response.StatusCode} {body}");
        return body;
    }

    /// <summary>A model of any family that writes a given reply after its prompt, one character
    /// per token, and then ends it; where <c>stops</c> says so it would rather end the turn there, the next character its
    /// second choice. The prompt is what the family's own renderer makes of the request.</summary>
    private sealed class ReplyModel : ModelBase
    {
        private readonly string _reply;
        private readonly Func<int, bool>? _stops;
        private readonly StringBuilder _seen = new();

        public ReplyModel(string path, string architecture, string reply, Func<int, bool>? stops = null) : base(path, BackendType.Cpu)
        {
            _reply = reply;
            _stops = stops;
            Config = new ModelConfig { Architecture = architecture, VocabSize = 128, NumLayers = 1,
                ChatTemplate = architecture == "qwen4exp" ? Qwen4ChatProtocolTests.Template.Value : null };
            Tokenizer = new AnthropicMessagesApiTests.CharTokenizer();
            _maxContextLength = 32_768;
        }

        public override bool SupportsKVStateSnapshot => true;
        public override bool SupportsCrossSequenceKvReuse => false;
        public override string KVStateFingerprint => "cut-off-tool-calls";
        public override long ComputeKVBlockByteSize(int tokenCount) => 4L * tokenCount;
        public override bool TryExtractKVBlock(int start, int count, Span<byte> destination) => true;
        public override bool TryInjectKVBlock(int start, int count, ReadOnlySpan<byte> source) => true;

        protected override float[] ForwardCore(int[] tokens)
        {
            foreach (int token in tokens)
                _seen.Append((char)token);
            // How much of the reply the context already ends with.
            string seen = _seen.ToString();
            int written = Math.Min(_reply.Length, seen.Length);
            while (written > 0 && !seen.EndsWith(_reply[..written], StringComparison.Ordinal))
                written--;
            var logits = new float[128];
            logits[written < _reply.Length ? _reply[written] : 1] = 10;
            if (_stops?.Invoke(written) == true) logits[1] = 20;   // the requests sample: no coin toss between the two
            return logits;
        }

        protected override void ResetKVCacheCore() => _seen.Clear();
    }
}
