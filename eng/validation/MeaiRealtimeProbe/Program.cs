// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Issue #525: a live spoken conversation with TensorSharp.Server through Microsoft.Extensions.AI's IRealtimeClient and
// IRealtimeClientSession, as an application has it: a microphone that never stops, replies played as they arrive.
//
//   dotnet run -c Release -- --endpoint http://127.0.0.1:5000/v1 --model NAME --out DIR [--voice V] [--instructions TEXT] [--language CODE] SCENARIO...
//
//   talk=WAV,WAV...     hands-free: each file is said in real time once the reply before it has been heard
//   barge=WAV,WAV       the second file is said while the reply to the first is being heard, which must be cut off: by the
//                       server while it is still being made, else by the client, which says how much of it was heard
//   tool=WAV            a question for the program's own get_weather function, which Microsoft.Extensions.AI invokes
//   manual=WAV          no turn detection: the client commits its audio and asks for the response
//   text=PROMPT         a typed conversation: seeded with two messages, answered in text
//   aside=WAV           after a spoken turn, a response beside the conversation, in text, to a message of its own
//   write=WAV           the user's speech written down in a conversation (TranscriptionOptions)
//   transcribe=WAV,...  a transcription session
//
// WAV: 16-bit PCM, any rate, any channels. For every reply DIR gets NAME-N.wav, and DIR/manifest.tsv its transcript for
// eng/lfm3/speech-whisper.py. Exit code 0 when every scenario did what it is for.
using System.ClientModel;
using System.ComponentModel;
using System.Diagnostics;
using System.Text;
using Microsoft.Extensions.AI;
using OpenAI.Realtime;
using RealtimeSessionOptions = Microsoft.Extensions.AI.RealtimeSessionOptions;
using RealtimeAudioFormat = Microsoft.Extensions.AI.RealtimeAudioFormat;
using RealtimeResponseStatus = Microsoft.Extensions.AI.RealtimeResponseStatus;

Console.OutputEncoding = Encoding.UTF8;
string endpoint = "http://127.0.0.1:5000/v1", model = "", directory = "meai-realtime";
string? voice = null, instructions = null, language = null;
var scenarios = new List<(string Name, string Argument)>();
for (int i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--endpoint": endpoint = args[++i]; break;
        case "--model": model = args[++i]; break;
        case "--out": directory = args[++i]; break;
        case "--voice": voice = args[++i]; break;
        case "--instructions": instructions = args[++i]; break;
        case "--language": language = args[++i]; break;
        default: string[] parts = args[i].Split('=', 2); scenarios.Add((parts[0], parts.Length > 1 ? parts[1] : "")); break;
    }
}
Directory.CreateDirectory(directory);
Console.WriteLine($"Microsoft.Extensions.AI {typeof(OpenAIRealtimeClient).Assembly.GetName().Version}, OpenAI {typeof(RealtimeClient).Assembly.GetName().Version}: {endpoint} {model}");

using IRealtimeClient client = new OpenAIRealtimeClient(new RealtimeClient(new ApiKeyCredential("not-needed"), new RealtimeClientOptions { Endpoint = new Uri(endpoint) }), model)
    .AsBuilder().UseFunctionInvocation().Build();
var manifest = new List<string>();
int failed = 0;
foreach ((string name, string argument) in scenarios)
{
    Console.WriteLine($"\n== {name}");
    var problems = new List<string>();
    try
    {
        await (name switch
        {
            "talk" => TalkAsync(argument, problems),
            "barge" => BargeAsync(argument, problems),
            "tool" => ToolAsync(argument, problems),
            "manual" => ManualAsync(argument, problems),
            "text" => TextAsync(argument, problems),
            "aside" => AsideAsync(argument, problems),
            "write" => WriteAsync(argument, problems),
            "transcribe" => TranscribeAsync(argument, problems),
            _ => throw new ArgumentException($"no scenario '{name}'"),
        });
    }
    catch (Exception ex) when (ex is not ArgumentException)
    {
        problems.Add(ex.ToString());
    }
    Console.WriteLine(problems.Count == 0 ? $"OK {name}" : $"FAILED {name}: {string.Join("; ", problems)}");
    if (problems.Count > 0) failed++;
}
File.WriteAllLines(Path.Combine(directory, "manifest.tsv"), manifest);
return failed == 0 ? 0 : 1;

RealtimeSessionOptions Spoken(bool turnDetection = true) => new()
{
    Instructions = instructions,
    Voice = voice,
    OutputModalities = ["audio"],
    InputAudioFormat = new RealtimeAudioFormat("audio/pcm", Talk.Rate),
    OutputAudioFormat = new RealtimeAudioFormat("audio/pcm", Talk.Rate),
    VoiceActivityDetection = new VoiceActivityDetectionOptions { Enabled = turnDetection, AllowInterruption = true },
    // The one way that the client has to name the conversation's language. A model that does not write down what it hears still goes by it.
    TranscriptionOptions = language == null ? null : new TranscriptionOptions { SpeechLanguage = language },
};

void Heard(string name, Reply reply, List<string> problems)
{
    string file = $"{name}-{manifest.Count}.wav";
    Wav.Write(Path.Combine(directory, file), reply.Audio.ToArray(), Talk.Rate);
    manifest.Add($"{Path.GetFileNameWithoutExtension(file)}\t{(reply.Text.Any(c => c >= 0x4e00) ? "zh" : language ?? "en")}\t{file}\t{reply.Text}");
    if (reply.Status != RealtimeResponseStatus.Completed) problems.Add($"the reply is {reply.Status}");
    if (string.IsNullOrWhiteSpace(reply.Text) || reply.Audio.Count == 0) problems.Add("the reply is empty");
}

async Task TalkAsync(string argument, List<string> problems)
{
    await using var talk = await Talk.BeginAsync(client, Spoken());
    foreach (string wav in argument.Split(','))
    {
        double said = await talk.SayAsync(Wav.Read(wav));
        Reply reply = await talk.AnswerAsync(said);
        Console.WriteLine($"  {Path.GetFileName(wav)}: {(reply.FirstAudio - said) * 1000:F0} ms from the end of the speech to the reply's first audio; {reply}");
        Heard("talk", reply, problems);
        await talk.HeardOutAsync(reply);
        await Task.Delay(700);
    }
    problems.AddRange(talk.Errors);
}

async Task BargeAsync(string argument, List<string> problems)
{
    string[] wavs = argument.Split(',');
    await using var talk = await Talk.BeginAsync(client, Spoken());
    Reply first = await talk.AnswerAsync(await talk.SayAsync(Wav.Read(wavs[0])), whole: false);
    // Someone who goes on within two seconds of the reply had not finished: their speech is one turn, and the reply was void.
    await Task.Delay(2200);
    double began = talk.Now, said = await talk.SayAsync(Wav.Read(wavs[1]));
    await first.Done.Task.WaitAsync(Talk.Patience);
    Reply second = await talk.AnswerAsync(said);
    Console.WriteLine($"  {first}\n  silent {(first.Silenced - began) * 1000:F0} ms after the user began to speak: {(first.Status == RealtimeResponseStatus.Cancelled ? "cut off by the server"
        : $"it was whole, and the server knows that {first.HeardUpTo?.TotalSeconds:F2} s of it were heard")}\n  {(second.FirstAudio - said) * 1000:F0} ms to {second}");
    if (double.IsNaN(first.Silenced) || first.Status != RealtimeResponseStatus.Cancelled && first.HeardUpTo == null) problems.Add($"the interrupted reply was not cut off ({first.Status})");
    Heard("barge", second, problems);
    problems.AddRange(talk.Errors);
}

async Task ToolAsync(string argument, List<string> problems)
{
    var asked = new List<string>();
    [Description("Gets the current weather of a city.")]
    string GetWeather([Description("The city")] string city)
    {
        asked.Add(city);
        return "17 degrees, light rain in the afternoon";
    }

    RealtimeSessionOptions options = Spoken();
    options = new RealtimeSessionOptions
    {
        Instructions = options.Instructions, Voice = options.Voice, OutputModalities = options.OutputModalities, InputAudioFormat = options.InputAudioFormat,
        OutputAudioFormat = options.OutputAudioFormat, VoiceActivityDetection = options.VoiceActivityDetection, TranscriptionOptions = options.TranscriptionOptions,
        Tools = [AIFunctionFactory.Create(GetWeather, "get_weather")],
    };
    await using var talk = await Talk.BeginAsync(client, options);
    double said = await talk.SayAsync(Wav.Read(argument));
    Reply reply = await talk.AnswerAsync(said);
    // The response that called says nothing more, or a word before it; the one after the function's result answers.
    if (reply.Calls.Count > 0) reply = await talk.NextReplyAsync();
    Console.WriteLine($"  get_weather({string.Join("; ", asked)}); {(reply.FirstAudio - said) * 1000:F0} ms to {reply}");
    if (asked.Count == 0) problems.Add("the model did not call the function");
    Heard("tool", reply, problems);
    problems.AddRange(talk.Errors);
}

async Task ManualAsync(string argument, List<string> problems)
{
    await using var talk = await Talk.BeginAsync(client, Spoken(turnDetection: false));
    double said = await talk.SayAsync(Wav.Read(argument));
    await Task.Delay(1500);
    if (talk.Replies > 0) problems.Add("the server answered by itself");
    await talk.Session.SendAsync(new InputAudioBufferCommitRealtimeClientMessage());
    double committed = talk.Now;
    await talk.Session.SendAsync(new CreateResponseRealtimeClientMessage());
    Reply reply = await talk.NextReplyAsync();
    Console.WriteLine($"  {(reply.FirstAudio - committed) * 1000:F0} ms from the commit to {reply}");
    Heard("manual", reply, problems);
    problems.AddRange(talk.Errors);
}

async Task TextAsync(string prompt, List<string> problems)
{
    await using var talk = await Talk.BeginAsync(client, new RealtimeSessionOptions { Instructions = instructions, OutputModalities = ["text"], MaxOutputTokens = 200 }, microphone: false);
    await talk.Session.SendAsync(new CreateConversationItemRealtimeClientMessage(new RealtimeConversationItem([new TextContent("My name is Ada.")], role: ChatRole.User)));
    await talk.Session.SendAsync(new CreateConversationItemRealtimeClientMessage(new RealtimeConversationItem([new TextContent("Hello Ada!")], role: ChatRole.Assistant)));
    await talk.Session.SendAsync(new CreateConversationItemRealtimeClientMessage(new RealtimeConversationItem([new TextContent(prompt)], role: ChatRole.User)));
    await talk.Session.SendAsync(new CreateResponseRealtimeClientMessage());
    Reply reply = await talk.NextReplyAsync();
    Console.WriteLine($"  {reply}");
    if (reply.Audio.Count > 0 || string.IsNullOrWhiteSpace(reply.Text) || reply.Status != RealtimeResponseStatus.Completed) problems.Add("no answer in text");
    problems.AddRange(talk.Errors);
}

async Task AsideAsync(string argument, List<string> problems)
{
    await using var talk = await Talk.BeginAsync(client, Spoken());
    Heard("aside", await talk.AnswerAsync(await talk.SayAsync(Wav.Read(argument))), problems);
    await talk.Session.SendAsync(new CreateResponseRealtimeClientMessage
    {
        ExcludeFromConversation = true, OutputModalities = ["text"], Instructions = "Answer with one word.", MaxOutputTokens = 50,
        Items = [new RealtimeConversationItem([new TextContent("What is the capital of France?")], role: ChatRole.User)],
    });
    Reply reply = await talk.NextReplyAsync();
    Console.WriteLine($"  beside the conversation: {reply}");
    if (!reply.Beside) problems.Add("the response joined the conversation");
    if (!reply.Text.Contains("Paris") && !reply.Text.Contains("巴黎")) problems.Add($"'{reply.Text}' is not the capital of France");
    problems.AddRange(talk.Errors);
}

async Task WriteAsync(string argument, List<string> problems)
{
    RealtimeSessionOptions options = Spoken();
    options = new RealtimeSessionOptions
    {
        Instructions = options.Instructions, Voice = options.Voice, OutputModalities = options.OutputModalities, InputAudioFormat = options.InputAudioFormat,
        OutputAudioFormat = options.OutputAudioFormat, VoiceActivityDetection = options.VoiceActivityDetection, TranscriptionOptions = new TranscriptionOptions { SpeechLanguage = language },
    };
    await using var talk = await Talk.BeginAsync(client, options);
    Heard("write", await talk.AnswerAsync(await talk.SayAsync(Wav.Read(argument))), problems);
    string written = await talk.NextTranscriptAsync();
    Console.WriteLine($"  the user said: {written}");
    if (string.IsNullOrWhiteSpace(written)) problems.Add($"the user's speech was not written down {talk.WhyNotWritten}");
    problems.AddRange(talk.Errors);
}

async Task TranscribeAsync(string argument, List<string> problems)
{
    var options = new RealtimeSessionOptions
    {
        SessionKind = RealtimeSessionKind.Transcription, InputAudioFormat = new RealtimeAudioFormat("audio/pcm", Talk.Rate),
        TranscriptionOptions = new TranscriptionOptions { SpeechLanguage = language }, VoiceActivityDetection = new VoiceActivityDetectionOptions { Enabled = true },
    };
    await using var talk = await Talk.BeginAsync(client, options);
    foreach (string wav in argument.Split(','))
    {
        double said = await talk.SayAsync(Wav.Read(wav));
        // What pauses as it speaks may be written down in parts.
        var parts = new List<string> { await talk.NextTranscriptAsync() };
        double first = talk.Now;
        await Task.Delay(1500);
        while (talk.NextTranscriptNow() is { } more) parts.Add(more);
        Console.WriteLine($"  {Path.GetFileName(wav)}: {(parts.Count == 1 ? $"{(first - said) * 1000:F0} ms to" : "")} \"{string.Join("\" \"", parts)}\"");
        if (parts.TrueForAll(string.IsNullOrWhiteSpace)) problems.Add($"nothing was written down {talk.WhyNotWritten}");
    }
    if (talk.Replies > 0) problems.Add("a transcription session answered");
    problems.AddRange(talk.Errors);
}

/// <summary>A response as the client hears it.</summary>
sealed class Reply
{
    public List<short> Audio { get; } = new();
    public string Text { get; set; } = "";
    public List<string> Calls { get; } = new();
    public string Status { get; set; } = "";
    public string Usage { get; set; } = "";
    public double Began { get; init; }
    public double FirstAudio { get; set; } = double.NaN;
    /// <summary>It is no part of the conversation.</summary>
    public bool Beside { get; init; }
    public string Item { get; set; } = "";
    /// <summary>When the loudspeaker stopped playing it because the user began to speak.</summary>
    public double Silenced { get; set; } = double.NaN;
    /// <summary>How much of it the server says was heard.</summary>
    public TimeSpan? HeardUpTo { get; set; }
    public TaskCompletionSource Done { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
    public TaskCompletionSource Speaks { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public override string ToString() => $"[{Status}, {Audio.Count / (double)Talk.Rate:F2} s of speech, {Usage}] {Text}{(Calls.Count > 0 ? $" -> {string.Join(", ", Calls)}" : "")}";
}

/// <summary>A session with a microphone that never stops, and a loudspeaker.</summary>
sealed class Talk : IAsyncDisposable
{
    public const int Rate = 24000;
    public static readonly TimeSpan Patience = TimeSpan.FromSeconds(60);

    private readonly CancellationTokenSource _stop = new();
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private readonly System.Threading.Channels.Channel<Reply> _replies = System.Threading.Channels.Channel.CreateUnbounded<Reply>();
    private readonly System.Threading.Channels.Channel<string> _transcripts = System.Threading.Channels.Channel.CreateUnbounded<string>();
    private readonly object _gate = new();
    private readonly Queue<(short[] Samples, TaskCompletionSource<double> Said)> _speech = new();
    private readonly List<Task> _running = new();

    private Talk(IRealtimeClientSession session) => Session = session;

    public IRealtimeClientSession Session { get; }

    public List<string> Errors { get; } = new();

    /// <summary>Why the server did not write down what the user said last.</summary>
    public string WhyNotWritten { get; private set; } = "";

    public int Replies { get; private set; }

    public double Now => _clock.Elapsed.TotalSeconds;

    public static async Task<Talk> BeginAsync(IRealtimeClient client, RealtimeSessionOptions options, bool microphone = true)
    {
        var talk = new Talk(await client.CreateSessionAsync(options));
        talk._running.Add(Task.Run(talk.ListenAsync));
        if (microphone) talk._running.Add(Task.Run(talk.MicrophoneAsync));
        return talk;
    }

    /// <summary>Say it into the microphone; when its last sample had been said.</summary>
    public Task<double> SayAsync(short[] samples)
    {
        var said = new TaskCompletionSource<double>(TaskCreationOptions.RunContinuationsAsynchronously);
        lock (_gate) _speech.Enqueue((samples, said));
        return said.Task;
    }

    /// <summary>The next response the server makes: once it is over, or once it speaks.</summary>
    public async Task<Reply> NextReplyAsync(bool whole = true)
    {
        Reply reply = await _replies.Reader.ReadAsync().AsTask().WaitAsync(Patience);
        await (whole ? reply.Done : reply.Speaks).Task.WaitAsync(Patience);
        return reply;
    }

    /// <summary>The reply to what had been said by <paramref name="said"/>. What pauses as it speaks may be answered in the pause, before it goes on.</summary>
    public async Task<Reply> AnswerAsync(double said, bool whole = true)
    {
        while (true)
        {
            Reply reply = await NextReplyAsync(whole);
            if (reply.Began >= said) return reply;
            Console.WriteLine($"  (to a pause in it: {reply})");
        }
    }

    public string? NextTranscriptNow() => _transcripts.Reader.TryRead(out string? written) ? written : null;

    public Task<string> NextTranscriptAsync() => _transcripts.Reader.ReadAsync().AsTask().WaitAsync(Patience);

    /// <summary>Until the loudspeaker has played the reply.</summary>
    public Task HeardOutAsync(Reply reply)
    {
        double left = reply.FirstAudio + reply.Audio.Count / (double)Rate - Now;
        return left > 0 ? Task.Delay(TimeSpan.FromSeconds(left)) : Task.CompletedTask;
    }

    private async Task MicrophoneAsync()
    {
        const int piece = Rate / 50;
        (short[]? Samples, TaskCompletionSource<double>? Said) now = default;
        int at = 0;
        try
        {
            for (long sent = 0; ; sent += piece)
            {
                double due = sent / (double)Rate - Now;
                if (due > 0) await Task.Delay(TimeSpan.FromSeconds(due), _stop.Token);
                var samples = new short[piece];
                if (now.Samples == null)
                    lock (_gate)
                        if (_speech.TryDequeue(out var next)) (now, at) = (next, 0);
                if (now.Samples != null)
                {
                    int count = Math.Min(piece, now.Samples.Length - at);
                    now.Samples.AsSpan(at, count).CopyTo(samples);
                    at += count;
                }
                var bytes = new byte[2 * piece];
                Buffer.BlockCopy(samples, 0, bytes, 0, bytes.Length);
                await Session.SendAsync(new InputAudioBufferAppendRealtimeClientMessage(new DataContent(bytes, "audio/pcm")), _stop.Token);
                if (now.Samples == null || at < now.Samples.Length) continue;
                now.Said!.SetResult(Now);
                now = default;
            }
        }
        catch (OperationCanceledException) { }
    }

    private async Task ListenAsync()
    {
        var replies = new Dictionary<string, Reply>();
        Reply? playing = null;
        try
        {
            await foreach (RealtimeServerMessage message in Session.GetStreamingResponseAsync(_stop.Token))
            {
                switch (message)
                {
                    case ErrorRealtimeServerMessage error:
                        Errors.Add($"the server says: {error.Error?.Message}");
                        // Nothing these scenarios do may fail: what waits for an answer need not wait on.
                        _replies.Writer.TryComplete(new InvalidOperationException(error.Error?.Message));
                        _transcripts.Writer.TryComplete(new InvalidOperationException(error.Error?.Message));
                        break;
                    case ResponseCreatedRealtimeServerMessage created when message.Type == RealtimeServerMessageType.ResponseCreated:
                        Replies++;
                        _replies.Writer.TryWrite(replies[created.ResponseId!] = new Reply
                        {
                            Began = Now, Beside = (created.RawRepresentation as RealtimeServerUpdateResponseCreated)?.Response.ConversationId == null,
                        });
                        break;
                    // The user began to speak: the loudspeaker falls silent, and where the reply was whole already the server is told
                    // how much of it was heard. Microsoft.Extensions.AI passes both on as they are.
                    case { RawRepresentation: RealtimeServerUpdateInputAudioBufferSpeechStarted }
                        when playing != null && double.IsNaN(playing.Silenced) && playing.FirstAudio + playing.Audio.Count / (double)Rate > Now:
                        playing.Silenced = Now;
                        if (playing.Done.Task.IsCompleted)
                            await Session.SendAsync(new RealtimeClientMessage
                            {
                                RawRepresentation = new RealtimeClientCommandConversationItemTruncate(playing.Item, 0, TimeSpan.FromMilliseconds((int)((Now - playing.FirstAudio) * 1000))),
                            }, _stop.Token);
                        break;
                    case { RawRepresentation: RealtimeServerUpdateConversationItemTruncated cut }:
                        replies.Values.First(reply => reply.Item == cut.ItemId).HeardUpTo = cut.AudioEndTime;
                        break;
                    case OutputTextAudioRealtimeServerMessage part when message.Type == RealtimeServerMessageType.OutputAudioDelta:
                    {
                        Reply reply = replies[part.ResponseId!];
                        if (reply.Audio.Count == 0) (reply.FirstAudio, reply.Item, playing) = (Now, part.ItemId!, reply);
                        byte[] bytes = Convert.FromBase64String(part.Audio!);
                        for (int i = 0; i + 1 < bytes.Length; i += 2) reply.Audio.Add(BitConverter.ToInt16(bytes, i));
                        reply.Speaks.TrySetResult();
                        break;
                    }
                    case OutputTextAudioRealtimeServerMessage part when message.Type == RealtimeServerMessageType.OutputAudioTranscriptionDelta || message.Type == RealtimeServerMessageType.OutputTextDelta:
                        replies[part.ResponseId!].Text += part.Text;
                        break;
                    // Microsoft.Extensions.AI 10.11 passes a text reply's pieces on as the SDK's own events (RawContentOnly).
                    case { RawRepresentation: RealtimeServerUpdateResponseOutputTextDelta part }:
                        replies[part.ResponseId].Text += part.Delta;
                        break;
                    case ResponseOutputItemRealtimeServerMessage item when message.Type == RealtimeServerMessageType.ResponseOutputItemDone:
                        foreach (FunctionCallContent call in item.Item?.Contents.OfType<FunctionCallContent>() ?? [])
                            replies[item.ResponseId!].Calls.Add($"{call.Name}({string.Join(", ", call.Arguments?.Select(a => $"{a.Key}: {a.Value}") ?? [])})");
                        break;
                    case ResponseCreatedRealtimeServerMessage done when message.Type == RealtimeServerMessageType.ResponseDone:
                    {
                        Reply reply = replies[done.ResponseId!];
                        reply.Status = done.Status ?? "?";
                        reply.Usage = done.Usage is { } usage ? $"{usage.InputTokenCount} tokens in, {usage.OutputTokenCount} out" : "no usage";
                        reply.Done.TrySetResult();
                        reply.Speaks.TrySetResult();
                        break;
                    }
                    case InputAudioTranscriptionRealtimeServerMessage written when message.Type == RealtimeServerMessageType.InputAudioTranscriptionCompleted:
                        _transcripts.Writer.TryWrite(written.Transcription ?? "");
                        break;
                    case InputAudioTranscriptionRealtimeServerMessage written when message.Type == RealtimeServerMessageType.InputAudioTranscriptionFailed:
                        WhyNotWritten = $"({written.Error?.Message})";
                        _transcripts.Writer.TryWrite("");
                        break;
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            Errors.Add($"the session broke: {ex.Message}");
            _replies.Writer.TryComplete(ex);
            _transcripts.Writer.TryComplete(ex);
        }
    }

    public async ValueTask DisposeAsync()
    {
        _stop.Cancel();
        await Task.WhenAll(_running).WaitAsync(Patience);
        await Session.DisposeAsync();
    }
}

static class Wav
{
    /// <summary>A 16-bit PCM file's sound at <see cref="Talk.Rate"/>, mono, without the silence around it.</summary>
    public static short[] Read(string path)
    {
        byte[] file = File.ReadAllBytes(path);
        int channels = 1, rate = 0, at = 12;
        while (true)
        {
            string id = Encoding.ASCII.GetString(file, at, 4);
            int size = BitConverter.ToInt32(file, at + 4);
            at += 8;
            if (id == "fmt ")
            {
                channels = BitConverter.ToInt16(file, at + 2);
                rate = BitConverter.ToInt32(file, at + 4);
                if (BitConverter.ToInt16(file, at + 14) != 16) throw new InvalidDataException($"{path} is not 16-bit PCM");
            }
            if (id == "data")
            {
                size = Math.Min(size, file.Length - at);
                var mono = new double[size / (2 * channels)];
                for (int i = 0; i < mono.Length; i++)
                    for (int c = 0; c < channels; c++) mono[i] += BitConverter.ToInt16(file, at + 2 * (i * channels + c)) / (double)channels;
                int first = Array.FindIndex(mono, v => Math.Abs(v) > 650), last = Array.FindLastIndex(mono, v => Math.Abs(v) > 650);
                return Resample(mono[Math.Max(0, first - rate / 20)..Math.Min(mono.Length, last + rate / 20)], rate);
            }
            at += size + (size & 1);
        }
    }

    private static short[] Resample(double[] from, int rate)
    {
        const int reach = 16;
        double step = rate / (double)Talk.Rate, cut = Math.Min(1, 1 / step);
        var to = new short[(int)(from.Length / step)];
        for (int i = 0; i < to.Length; i++)
        {
            double at = i * step, sum = 0, weight = 0;
            for (int j = (int)Math.Ceiling(at - reach / cut); j <= at + reach / cut; j++)
            {
                double x = (j - at) * cut, w = Math.Abs(x) < 1e-9 ? 1 : Math.Sin(Math.PI * x) / (Math.PI * x) * (0.5 + 0.5 * Math.Cos(Math.PI * x / reach));
                weight += w;
                if (j >= 0 && j < from.Length) sum += w * from[j];
            }
            to[i] = (short)Math.Clamp(sum / weight, short.MinValue, short.MaxValue);
        }
        return to;
    }

    public static void Write(string path, short[] samples, int rate)
    {
        using var file = new BinaryWriter(File.Create(path));
        file.Write("RIFF"u8); file.Write(36 + 2 * samples.Length); file.Write("WAVEfmt "u8); file.Write(16); file.Write((short)1); file.Write((short)1);
        file.Write(rate); file.Write(2 * rate); file.Write((short)2); file.Write((short)16); file.Write("data"u8); file.Write(2 * samples.Length);
        foreach (short sample in samples) file.Write(sample);
    }
}
