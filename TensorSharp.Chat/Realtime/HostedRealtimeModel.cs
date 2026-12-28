// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Server.Hosting;

namespace TensorSharp.Server.Realtime
{
    /// <summary>The loaded model in one live conversation: a session of its own on the host's engine, whose requests are batched with
    /// every other one's.</summary>
    internal sealed class HostedRealtimeModel : IRealtimeModel
    {
        private readonly ModelService _service;
        private readonly ServerHostingOptions _hosting;
        private readonly ModelBase _model;
        private readonly ISpeechOutputModel? _speaker;
        private readonly ISpokenTurnModel? _judge;
        private readonly ChatSession _session = new();
        private string? _promptLanguage;

        public HostedRealtimeModel(ModelService service, ServerHostingOptions hosting)
        {
            _service = service ?? throw new ArgumentNullException(nameof(service));
            _hosting = hosting ?? throw new ArgumentNullException(nameof(hosting));
            _model = service.Model ?? throw new InvalidOperationException("No model is loaded.");
            _speaker = service.HasSpeechOutput ? service.SpeechOutputModel : null;
            _judge = service.SpokenTurnModel;
        }

        public string Name => _service.LoadedModelName;

        public IReadOnlyList<string> Voices => _speaker?.SpeechVoices ?? Array.Empty<string>();

        public int SpeechRate => _speaker?.SpeechSampleRate ?? 24000;

        public SpokenTurnPolicy? TurnPolicy => _judge?.SpokenTurnPolicy;

        public bool Transcribes => _model is ISpeechTranscribingModel;

        public bool HearsItsReplies => _judge?.HearsItsOwnReplies ?? false;

        public string InterruptedReplyMark => _judge?.InterruptedReplyMark ?? "…";

        /// <summary>The language the letters tell; Latin ones are taken for English.</summary>
        public string? LanguageOf(string? text)
            => string.IsNullOrWhiteSpace(text) ? null : _speaker?.SpeechLanguageOf(text, null) ?? (text.Any(char.IsLetter) ? "en" : null);

        public Task<SpokenTurnState> JudgeTurnAsync(string clip, string? language, string? lastReply, CancellationToken cancellationToken)
        {
            RequireModel();
            return _service.JudgeSpokenTurnAsync(clip, language, lastReply, cancellationToken);
        }

        public IAsyncEnumerable<ChatStreamUpdate> ReplyAsync(RealtimeReplyRequest request, CancellationToken cancellationToken)
        {
            RequireModel();
            if (request.Speaks && _speaker != null) request = request with { History = WithSpokenPrompt(request) };
            return _service.LiveReplyStreamAsync(_session, request, _hosting.ResolveMaxTokens(request.MaxTokens),
                request.Sampling ?? _hosting.SamplingDefaultsFor(_model).Values.Clone(), cancellationToken);
        }

        public async IAsyncEnumerable<string> TranscribeAsync(string clip, RealtimeTranscription options, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            RequireModel();
            if (_model is not ISpeechTranscribingModel writer)
                throw new NotSupportedException($"{Name} does not write down what it hears.");
            (string system, string text) = writer.TranscriptionPrompt(options.Language);
            var asked = new List<ChatMessage>();
            if (!string.IsNullOrEmpty(system)) asked.Add(new ChatMessage { Role = "system", Content = system });
            asked.Add(new ChatMessage { Role = "user", Content = text ?? "", AudioPaths = new List<string> { clip } });
            // No one speaks more than some tokens a second.
            double seconds = new FileInfo(clip).Length / (2.0 * SpeechDetector.SampleRate);
            using var session = new ChatSession();
            await foreach (ChatStreamUpdate update in _service.ChatStreamWithMetricsAsync(session, asked, _hosting.ResolveMaxTokens(64 + (int)(16 * seconds)),
                cancellationToken, SamplingConfig.Greedy).ConfigureAwait(false))
                if (!string.IsNullOrEmpty(update.Piece)) yield return update.Piece;
        }

        public ValueTask DisposeAsync()
        {
            _service.DisposeSession(_session);
            return ValueTask.CompletedTask;
        }

        /// <summary>The conversation goes on with the model it began with, or not at all.</summary>
        private void RequireModel()
        {
            if (!ReferenceEquals(_service.Model, _model)) throw new ModelUnloadedException();
        }

        /// <summary>The conversation with the prompt the model speaks with: the client's, else the model's own, and how to use the
        /// client's functions.</summary>
        private List<ChatMessage> WithSpokenPrompt(RealtimeReplyRequest request)
        {
            // The model's own prompt keeps the first language the conversation turned out to be in: with another one the model
            // would have to read all of it anew.
            string language = request.Language ?? (_promptLanguage ??= request.LikelyLanguage);
            List<ChatMessage> history = ChatGenerationPipeline.WithSpokenSystemPrompt(request.History, _speaker, language);
            if (request.Tools is not { Count: > 0 } || _speaker.SpokenReplyToolsPrompt(language) is not { Length: > 0 } functions) return history;
            var result = new List<ChatMessage>(history);
            int system = result.FindIndex(message => message.Role is "system" or "developer");
            if (system < 0)
            {
                result.Insert(0, new ChatMessage { Role = "system", Content = functions });
                return result;
            }
            ChatMessage with = result[system].WithRole(result[system].Role);
            with.Content = string.IsNullOrEmpty(with.Content) ? functions : with.Content + "\n\n" + functions;
            result[system] = with;
            return result;
        }
    }
}
