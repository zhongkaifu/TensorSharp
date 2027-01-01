// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Collections.Concurrent;
using System.Text.Json;

namespace TensorAgent.Core.Sessions;

/// <summary>
/// The message a turn answers, as the transcript has it. On a call more is said while the agent works, so the answer's place is behind this message
/// rather than at the end; and where the agent has read another one meanwhile (<see cref="ConversationRecorder.Told"/>), behind that.
/// </summary>
public sealed class AskedMessage
{
    // Messages have no ids: it is known by what it says, and by which of those that say the same it is.
    private StoredMessage _message;
    private int _nth;

    internal AskedMessage(IReadOnlyList<StoredMessage> messages, int index) => (_message, _nth) = (messages[index], Nth(messages, index));

    /// <summary>The newest message of a chat request, or null where it has none.</summary>
    public static AskedMessage? Of(JsonElement body)
    {
        try
        {
            return ConversationRecorder.MessagesOf(body) is { Count: > 0 } messages ? new AskedMessage(messages, messages.Count - 1) : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    internal void Set(IReadOnlyList<StoredMessage> messages, int index) => (_message, _nth) = (messages[index], Nth(messages, index));

    /// <summary>Where it is in a transcript, or -1.</summary>
    internal int In(IReadOnlyList<StoredMessage> messages)
    {
        for (int i = 0, same = 0; i < messages.Count; i++)
            if (Same(messages[i], _message) && ++same == _nth)
                return i;
        return -1;
    }

    private static int Nth(IReadOnlyList<StoredMessage> messages, int index) => messages.Take(index + 1).Count(message => Same(message, messages[index]));

    internal static bool Same(StoredMessage a, StoredMessage b) => a.Role == b.Role && a.Call == b.Call && a.Content == b.Content;
}

/// <summary>
/// Keeps the saved transcript in step with what the page is doing.
///
/// <para>
/// The Web UI holds its history in the page and nowhere else: reload it and the
/// conversation is gone. On a desktop that is fine, because the tab stays open. On a
/// phone the app is suspended and killed constantly, and a chat the user had this
/// morning has to still be there this afternoon, so the transcript is written on this
/// side instead.
/// </para>
/// <para>
/// The binding is the awkward part. The engine's session id and the app's
/// conversation id are different things with different lifetimes — a resumed
/// conversation gets a brand-new engine session, because the model's KV cache did not
/// survive the app being killed — so the two are joined when the session is created
/// and the join is what lets a chat request, which knows only its session, be filed
/// under the right conversation.
/// </para>
/// </summary>
public sealed class ConversationRecorder
{
    private readonly ConversationStore _store;
    // A turn's end and what is said on a call meanwhile come at any time, and each changes the transcript that it reads.
    private readonly object _writing = new();
    private readonly ConcurrentDictionary<string, string> _sessionToConversation = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, byte> _acceptedShareIds = new(StringComparer.Ordinal);
    private int _binds;
    private string? _current;

    public ConversationRecorder(ConversationStore store)
        => _store = store ?? throw new ArgumentNullException(nameof(store));

    /// <summary>
    /// Bind an engine session to a conversation, creating the conversation when the
    /// page asked for a new one. Returns the conversation now backing that session.
    /// </summary>
    /// <param name="sessionId">The engine session the page just created.</param>
    /// <param name="requested">The conversation id the page asked to resume, or "new"/null for a fresh one.</param>
    public Conversation Bind(string sessionId, string? requested)
    {
        Conversation? conversation = requested is { Length: > 0 } id && !string.Equals(id, "new", StringComparison.Ordinal)
            ? _store.Load(id)
            : null;
        // An empty conversation is one nobody has typed into yet, so a second session
        // asking for a new chat gets that one rather than another beside it. Without
        // this, every launch of the app leaves a row behind.
        conversation ??= _store.MostRecentEmpty();
        conversation ??= _store.Create();
        _sessionToConversation[sessionId] = conversation.Id;
        Volatile.Write(ref _current, conversation.Id);
        Interlocked.Increment(ref _binds);
        return conversation;
    }

    /// <summary>
    /// True until the first chat of this app launch has been opened.
    ///
    /// <para>
    /// The page cannot tell its own first load apart from its fourth, and the two want
    /// opposite things. Opening the app should show a clean composer; a page that is
    /// merely coming back -- WebKit kills the content process of a WebView whose view
    /// left the window, and the reload lands in an app that never stopped, sometimes
    /// with a turn still generating on this side -- must return to the chat it was in.
    /// This side does know, because it is the app: a launch is a new process, and a
    /// new process has bound nothing yet.
    /// </para>
    /// <para>
    /// Counted rather than derived from <see cref="_sessionToConversation"/>, which
    /// empties again as sessions are disposed and would make a long-running app look
    /// freshly launched every time the user closed a chat.
    /// </para>
    /// </summary>
    public bool IsColdLaunch => Volatile.Read(ref _binds) == 0;

    /// <summary>
    /// The chat the page is in right now, or null before it has opened one.
    ///
    /// <para>
    /// What a reloading page comes back to. The obvious substitute — the newest saved
    /// conversation — is wrong twice over. It is not necessarily the one the user was
    /// reading, because opening an older chat from the menu saves nothing and so moves
    /// nothing to the top; and it can never be the empty chat a launch just opened,
    /// because <see cref="ConversationStore.List"/> omits conversations with no
    /// messages. That second case is the ordinary one: launch the app, go and look at
    /// the model list, come back to find yesterday's chat instead of the clean one you
    /// were given.
    /// </para>
    /// <para>
    /// Every route into a chat goes through <see cref="Bind"/> — the new-chat button,
    /// the menu rows, and the native Chats page — so this follows the page wherever it
    /// goes without the page having to report it.
    /// </para>
    /// </summary>
    public string? CurrentConversationId => Volatile.Read(ref _current);

    /// <summary>Forget a session that has been disposed. The conversation itself is untouched.</summary>
    public void Release(string sessionId) => _sessionToConversation.TryRemove(sessionId, out _);

    /// <summary>The conversation a session is filed under, or null when it was never bound.</summary>
    public string? ConversationFor(string sessionId)
        => _sessionToConversation.TryGetValue(sessionId, out string? id) ? id : null;

    /// <summary>
    /// Record the answer a turn produced, once it has finished.
    ///
    /// <para>
    /// <see cref="Record"/> alone is not enough, and the gap is the one that hurts on
    /// a phone. It runs when a request arrives, so it saves the history the page sent
    /// — which does not yet contain the reply that request is about to generate. The
    /// reply is only written down when the NEXT request carries it, so a user who
    /// asks a question, reads the answer and switches away loses exactly the answer
    /// they were reading. This closes the turn instead of waiting for another one.
    /// </para>
    /// </summary>
    /// <param name="sessionId">The session the answer belongs to.</param>
    /// <param name="content">The assistant's text, as the page assembled it.</param>
    /// <param name="thinking">Its reasoning, when the model produced any.</param>
    /// <param name="artifacts">Files the turn's tools produced, as the page's chips name them.</param>
    /// <param name="imageUrl">The picture an image model made this turn, which may be all it made.</param>
    /// <param name="videoUrl">The clip a video model made this turn, likewise.</param>
    /// <param name="audioUrl">That clip's soundtrack, when it is a separate file rather than inside the clip.</param>
    /// <param name="stats">The model's terminal counters, when supplied by a text turn.</param>
    /// <param name="image">What the picture was made from, or the readings an image turn offered
    /// instead of making one (see <see cref="ImageTurnRecord"/>).</param>
    /// <param name="spoken">A spoken reply's id, WAV and length (its <c>done</c> frame); its
    /// <c>audioUrl</c> is kept without a clip.</param>
    /// <param name="asked">What it answers, and stands behind; without it, at the end.</param>
    public void Complete(
        string sessionId, string content, string? thinking = null,
        IReadOnlyList<StoredArtifact>? artifacts = null, string? imageUrl = null,
        string? videoUrl = null, string? audioUrl = null, StoredTurnStats? stats = null,
        ImageTurnRecord? image = null, IReadOnlyList<JsonElement>? knowledgeSources = null,
        SpokenReplyRecord? spoken = null, AskedMessage? asked = null)
    {
        // Image/video completion frames carry zero-token placeholder counters. Keep
        // actual LLM counters when a text turn also produced media through a tool.
        if (stats?.TokenCount == 0 && (!string.IsNullOrEmpty(imageUrl) || !string.IsNullOrEmpty(videoUrl)))
            stats = null;
        if (string.IsNullOrEmpty(content) && string.IsNullOrEmpty(thinking) && artifacts is not { Count: > 0 }
            && string.IsNullOrEmpty(imageUrl) && string.IsNullOrEmpty(videoUrl))
            return;
        try
        {
            string? conversationId = ConversationFor(sessionId);
            if (conversationId is null)
                return;

            var answer = new StoredMessage
            {
                Role = "assistant",
                Content = content,
                Thinking = string.IsNullOrEmpty(thinking) ? null : thinking,
                Stats = stats,
                // The file a turn produced is usually the whole point of the turn — the
                // PDF, the spreadsheet, the clip. It arrives on the frames rather than in
                // the answer (a small model repeats a link erratically), so it is written
                // down here or it is lost the moment the user opens another chat.
                Artifacts = artifacts is { Count: > 0 } ? new List<StoredArtifact>(artifacts) : null,
                KnowledgeSources = knowledgeSources is { Count: > 0 } ? knowledgeSources.Select(source => source.Clone()).ToList() : null,
                ImageUrl = string.IsNullOrEmpty(imageUrl) ? null : imageUrl,
                VideoUrl = string.IsNullOrEmpty(videoUrl) ? null : videoUrl,
                AudioUrl = string.IsNullOrEmpty(videoUrl) || string.IsNullOrEmpty(audioUrl) ? null : audioUrl,
            };
            // A spoken reply: its WAV is the player and the download a reopened chat shows, and
            // its id is what lets the next turn reuse the cached prompt across it.
            spoken?.ApplyTo(answer);
            image?.ApplyTo(answer);
            lock (_writing)
            {
                if (_store.Load(conversationId) is not { } conversation)
                    return;
                List<StoredMessage> messages = conversation.Messages;
                int at = (asked?.In(messages) ?? -1) + 1;
                if (at == 0)
                    at = messages.Count > 0 && IsAnswer(messages[^1]) ? messages.Count - 1 : messages.Count;
                // An answer that arrives twice for the same turn replaces the first: a
                // regenerated reply is a correction, not a second message.
                if (at < messages.Count && IsAnswer(messages[at]))
                    messages.RemoveAt(at);
                messages.Insert(at, answer);
                _store.Save(conversation);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            // Same reasoning as Record: a lost transcript must not cost the answer.
        }
    }

    /// <summary>
    /// Build a steering turn after the interrupted response has been saved. The
    /// page may have missed tokens while the user typed, so the durable transcript
    /// supplies the prefix and the request supplies only the newest user message.
    /// </summary>
    public JsonElement SteeringRequest(string sessionId, JsonElement body)
    {
        if (!body.TryGetProperty("messages", out JsonElement messages)
            || messages.ValueKind != JsonValueKind.Array || messages.GetArrayLength() == 0)
            throw new ArgumentException("Steering requires a user message.", nameof(body));
        JsonElement guidance = messages[messages.GetArrayLength() - 1];
        if (guidance.ValueKind != JsonValueKind.Object
            || !guidance.TryGetProperty("role", out JsonElement role) || role.GetString() != "user")
            throw new ArgumentException("Steering requires a user message.", nameof(body));

        Conversation? conversation = ConversationFor(sessionId) is { } id ? _store.Load(id) : null;
        using var output = new MemoryStream();
        using (var writer = new Utf8JsonWriter(output))
        {
            writer.WriteStartObject();
            foreach (JsonProperty property in body.EnumerateObject())
            {
                if (property.Name == "messages")
                    continue;
                if (property.Name == "shareIds" && property.Value.ValueKind == JsonValueKind.Array)
                {
                    // The retired reader may never have received the headers that
                    // acknowledged a shared draft. Its accepted request already owns
                    // that draft, so a continuation must not lease it a second time.
                    writer.WritePropertyName("shareIds");
                    writer.WriteStartArray();
                    foreach (JsonElement shared in property.Value.EnumerateArray())
                        if (shared.ValueKind != JsonValueKind.String || !_acceptedShareIds.ContainsKey(shared.GetString()!))
                            shared.WriteTo(writer);
                    writer.WriteEndArray();
                }
                else
                    property.WriteTo(writer);
            }
            writer.WritePropertyName("messages");
            writer.WriteStartArray();
            if (conversation?.Messages is { Count: > 0 } saved)
            {
                // Asked for on a call, it may stand in the transcript already (Keep), with more
                // behind it that it is not to be answered with.
                int known = AskedMessage.Of(body)?.In(saved) ?? -1;
                foreach (StoredMessage message in known < 0 ? saved : saved.Take(known))
                    JsonSerializer.Serialize(writer, message, ConversationStore.Json);
                // Cancellation can happen before the original request's acceptance
                // hook, with an older conversation already saved. Keep that unsaved
                // incoming suffix as well as the user's newest guidance.
                for (int i = saved.Count; known < 0 && i < messages.GetArrayLength() - 1; i++)
                    messages[i].WriteTo(writer);
            }
            else
            {
                // During the first prefill, acceptance may not have recorded the
                // request yet. Preserve its original question from the sent prefix.
                for (int i = 0; i < messages.GetArrayLength() - 1; i++)
                    messages[i].WriteTo(writer);
            }
            guidance.WriteTo(writer);
            writer.WriteEndArray();
            writer.WriteEndObject();
        }
        using JsonDocument document = JsonDocument.Parse(output.ToArray());
        return document.RootElement.Clone();
    }

    /// <summary>
    /// Record one accepted chat turn.
    ///
    /// <para>
    /// The whole <c>messages</c> array is written rather than only the newest message,
    /// because the page is the authority on what the conversation contains: it may
    /// have edited a message, dropped one, or started from a resumed transcript. Taking
    /// the array wholesale means the saved copy is whatever the page believes, which is
    /// what the user will see when they come back to it.
    /// </para>
    /// <para>
    /// Failures here are swallowed. This runs on the request path of a turn the user
    /// is waiting for, and losing a saved transcript is a smaller harm than failing the
    /// generation that produced it.
    /// </para>
    /// </summary>
    /// <param name="accepted">False for queued guidance persisted before its cancelled producer starts; shared drafts remain pending.</param>
    public void Record(string sessionId, JsonElement body, bool accepted = true)
    {
        lock (_writing)
            Write(sessionId, body, accepted, static (saved, sent) =>
            {
                // The agent is sent no more than it is to answer. What was said on a call behind that, and is kept already, stays there.
                int asked = sent.Count == 0 ? -1 : new AskedMessage(sent, sent.Count - 1).In(saved);
                if (asked >= 0 && saved.Skip(asked + 1).All(message => message.Call is not null))
                    sent.AddRange(saved.Skip(asked + 1));
            });
    }

    /// <summary>
    /// Keep what was said on a call since the last turn, or while one runs: the page sends its whole transcript, as it does with a turn.
    /// An answer that has come while this was on its way stays behind what it answers. False: the session has no chat to keep it in.
    /// </summary>
    public bool Keep(string sessionId, JsonElement body)
    {
        lock (_writing)
            return Write(sessionId, body, accepted: true, static (saved, sent) =>
            {
                int answer = saved.FindLastIndex(IsAnswer);
                int asked = answer < 1 ? -1 : new AskedMessage(saved, answer - 1).In(sent);
                if (asked >= 0 && (asked + 1 == sent.Count || !IsAnswer(sent[asked + 1])))
                    sent.Insert(asked + 1, saved[answer]);
            });
    }

    /// <summary>
    /// The agent has read one more message in the turn that it was in already: it stands behind what that was answering, and the answer is one to both.
    /// Written down here because the page that sent it may show another chat by now.
    /// </summary>
    public void Told(string sessionId, JsonElement message, AskedMessage? asked)
    {
        try
        {
            if (asked is null || ConversationFor(sessionId) is not { } conversationId || message.Deserialize<StoredMessage>(ConversationStore.Json) is not { } told)
                return;
            lock (_writing)
            {
                if (_store.Load(conversationId) is not { Messages: { } messages } conversation || asked.In(messages) is not (>= 0 and int at)
                    || AskedMessage.Same(messages[at], told)) // (A repeated request.)
                    return;
                if (messages.FindIndex(at + 1, waiting => AskedMessage.Same(waiting, told)) is >= 0 and int waited)
                    messages.RemoveAt(waited);
                messages.Insert(at + 1, told);
                asked.Set(messages, at + 1);
                _store.Save(conversation);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            // As in Record.
        }
    }

    /// <summary>Which of a chat's messages a turn is still to answer; null where the answer is there, or none of them is the turn's.</summary>
    public int? Unanswered(IReadOnlyList<StoredMessage> messages, AskedMessage? asked)
    {
        lock (_writing)
            return asked?.In(messages) is >= 0 and int at && (at + 1 == messages.Count || !IsAnswer(messages[at + 1])) ? at : null;
    }

    /// <summary>An answer of the chat's agent, not something the voice of a call said.</summary>
    private static bool IsAnswer(StoredMessage message) => message.Role == "assistant" && message.Call is null;

    /// <summary>The messages of a chat request, or null where it has none.</summary>
    internal static List<StoredMessage>? MessagesOf(JsonElement body)
        => body.ValueKind == JsonValueKind.Object && body.TryGetProperty("messages", out JsonElement messages) && messages.ValueKind == JsonValueKind.Array
            ? messages.EnumerateArray().Select(message => message.Deserialize<StoredMessage>(ConversationStore.Json)).OfType<StoredMessage>().ToList()
            : null;

    /// <summary>Under <see cref="_writing"/>. False: there is no conversation to write it into.</summary>
    /// <param name="merge">Given the messages that the transcript has, and those that it is to have from now on.</param>
    private bool Write(string sessionId, JsonElement body, bool accepted, Action<List<StoredMessage>, List<StoredMessage>> merge)
    {
        try
        {
            string? conversationId = ConversationFor(sessionId);
            if (conversationId is null)
                return false;
            Conversation? conversation = _store.Load(conversationId);
            if (conversation is null)
                return false;

            if (MessagesOf(body) is { } sent)
            {
                // What each picture was made from is written down when the picture is (see
                // Complete), and the next image turn plans from it. The page copies it into
                // its history too, but a copy that lacks it -- a page from before it existed,
                // or one that rebuilt an entry -- must not erase it here, or the picture would
                // read as one drawn from the words before it. Only a picture with no record
                // at all is left to that reading.
                var madeFrom = new Dictionary<string, ImageTurnRecord>(StringComparer.Ordinal);
                foreach (StoredMessage known in conversation.Messages)
                {
                    if (known.ImageUrl is { Length: > 0 } url && ImageTurnRecord.MadeFrom(known) is { } record)
                        madeFrom[url] = record;
                }
                foreach (StoredMessage stored in sent)
                {
                    if (stored.ImagePlan is null && stored.ImageUrl is { Length: > 0 } picture
                        && madeFrom.TryGetValue(picture, out ImageTurnRecord? record))
                        record.ApplyTo(stored);
                }
                merge(conversation.Messages, sent);
                conversation.Messages = sent;
            }
            if (body.TryGetProperty("model", out JsonElement model) && model.GetString() is { Length: > 0 } name)
                conversation.ModelId = name;
            if (body.TryGetProperty("think", out JsonElement think) && think.ValueKind is JsonValueKind.True or JsonValueKind.False)
            {
                conversation.Think = think.GetBoolean();
                // The page sends a level only while reasoning is on, so a turn with it off says nothing about the
                // chat's level and keeps the one it had.
                if (conversation.Think)
                    conversation.ReasoningEffort = body.TryGetProperty("reasoning_effort", out JsonElement effort)
                        && effort.ValueKind == JsonValueKind.String
                        && TensorSharp.Runtime.ReasoningEffort.TryNormalize(effort.GetString(), out string? level)
                            ? level : null;
            }
            // Omission never inherits a different conversation's library scope.
            conversation.KnowledgeCollections = body.TryGetProperty("knowledgeCollections", out JsonElement collections)
                && collections.ValueKind == JsonValueKind.Array
                ? collections.EnumerateArray().Where(item => item.ValueKind == JsonValueKind.String)
                    .Select(item => item.GetString()!).Where(id => !string.IsNullOrWhiteSpace(id)).Distinct(StringComparer.Ordinal).ToList()
                : new List<string>();
            if (body.TryGetProperty("skills", out JsonElement skills) && skills.ValueKind == JsonValueKind.Array)
            {
                conversation.Skills.Clear();
                foreach (JsonElement skill in skills.EnumerateArray())
                    if (skill.GetString() is { Length: > 0 } skillName)
                        conversation.Skills.Add(skillName);
                conversation.SkillsExplicit = true;
            }
            else
            {
                // The page omits `skills` only for an untouched selection, where the
                // host is free to infer a route. Do not turn an inferred skill into a
                // sticky user choice when this conversation is reopened.
                conversation.Skills.Clear();
                conversation.SkillsExplicit = false;
            }

            _store.Save(conversation);
            if (accepted && body.TryGetProperty("shareIds", out JsonElement shared) && shared.ValueKind == JsonValueKind.Array)
                foreach (JsonElement item in shared.EnumerateArray())
                    if (item.ValueKind == JsonValueKind.String && item.GetString() is { Length: > 0 } shareId)
                        _acceptedShareIds.TryAdd(shareId, 0);
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            // See Record: a lost transcript must not cost the user their answer.
            return false;
        }
    }
}
