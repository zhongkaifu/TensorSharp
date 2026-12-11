// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Text.Json;

namespace TensorAgent.Tests;

/// <summary>
/// The reasoning-effort level from Settings ("Reasoning effort"): a new chat starts at it, a saved chat keeps its own,
/// and a turn names it only while reasoning is on.
/// </summary>
public sealed partial class WebUiPageTests
{
    [WebJavaScriptFact]
    public void ANewChatThinksAtTheSettingsLevel()
    {
        JsonElement result = Run("""
            R['/api/agent/settings'] = { thinkByDefault: true, reasoningEffort: 'low', defaultSkills: [], skillsEnabled: true, maxTokens: 2048 };
            R['/api/chat'] = { __sse: [{ token: 'Four.' }, { done: true, truncated: false }] };
            """, """
            __page.byId['text'].value = 'What is 2+2?';
            __page.byId['send'].dispatch('click');
            return settle(20).then(function () {
              return { sent: __page.requests('/api/chat').map(function (c) { return c.body; }) };
            });
            """);

        JsonElement body = result.GetProperty("sent")[0];
        Assert.True(body.GetProperty("think").GetBoolean());
        Assert.Equal("low", body.GetProperty("reasoning_effort").GetString());
    }

    [WebJavaScriptFact]
    public void ATurnWithReasoningOffOrAtTheModelsDefault_NamesNoLevel()
    {
        JsonElement off = Run("""
            R['/api/agent/settings'] = { thinkByDefault: false, reasoningEffort: 'low', defaultSkills: [], skillsEnabled: true, maxTokens: 2048 };
            R['/api/chat'] = { __sse: [{ token: 'Four.' }, { done: true, truncated: false }] };
            """, """
            __page.byId['text'].value = 'What is 2+2?';
            __page.byId['send'].dispatch('click');
            return settle(20).then(function () {
              return { sent: __page.requests('/api/chat').map(function (c) { return c.body; }) };
            });
            """);
        JsonElement offBody = off.GetProperty("sent")[0];
        Assert.False(offBody.GetProperty("think").GetBoolean());
        Assert.False(offBody.TryGetProperty("reasoning_effort", out _));

        // An empty level is the model's own default, and a value no level is spelled as is read the same way: the
        // request is never refused for a hand-edited settings file.
        foreach (string level in new[] { "", "max" })
        {
            JsonElement byDefault = Run($$"""
                R['/api/agent/settings'] = { thinkByDefault: true, reasoningEffort: '{{level}}', defaultSkills: [], skillsEnabled: true, maxTokens: 2048 };
                R['/api/chat'] = { __sse: [{ token: 'Four.' }, { done: true, truncated: false }] };
                """, """
                __page.byId['text'].value = 'What is 2+2?';
                __page.byId['send'].dispatch('click');
                return settle(20).then(function () {
                  return { sent: __page.requests('/api/chat').map(function (c) { return c.body; }) };
                });
                """);
            JsonElement body = byDefault.GetProperty("sent")[0];
            Assert.True(body.GetProperty("think").GetBoolean());
            Assert.False(body.TryGetProperty("reasoning_effort", out _));
        }
    }

    [WebJavaScriptFact]
    public void AReopenedChatKeepsTheLevelItWasHeldAt()
    {
        JsonElement result = Run("""
            R['/api/agent/settings'] = { thinkByDefault: true, reasoningEffort: 'low', defaultSkills: [], skillsEnabled: true, maxTokens: 2048 };
            R['/api/agent/conversations'] = { conversations: [{ id: 'saved', title: 'Old chat', updatedAt: '2026-09-01T10:00:00Z', messageCount: 2 }] };
            R['/api/sessions?conversation=saved'] = {
              sessionId: 's9', conversationId: 'saved', think: true, reasoningEffort: 'high', skills: [],
              messages: [{ role: 'user', content: 'yesterday' }, { role: 'assistant', content: 'indeed' }]
            };
            R['/api/chat'] = { __sse: [{ token: 'Sure.' }, { done: true, truncated: false }] };
            """, """
            return Promise.resolve(window.TensorAgent.openConversation('saved')).then(function () {
              return settle(20);
            }).then(function () {
              __page.byId['text'].value = 'and today?';
              __page.byId['send'].dispatch('click');
              return settle(20);
            }).then(function () {
              return { sent: __page.requests('/api/chat').map(function (c) { return c.body; }) };
            });
            """);

        JsonElement body = result.GetProperty("sent")[0];
        Assert.Equal("high", body.GetProperty("reasoning_effort").GetString());
    }

    [WebJavaScriptFact]
    public void ALevelChosenInSettings_ReachesTheChatNothingWasSentIn()
    {
        JsonElement result = Run("""
            var level = 'low';
            R['/api/agent/settings'] = function () {
              return { thinkByDefault: true, reasoningEffort: level, defaultSkills: [], skillsEnabled: true, maxTokens: 2048 };
            };
            R['/api/chat'] = { __sse: [{ token: 'Four.' }, { done: true, truncated: false }] };
            """, """
            level = 'medium';
            window.TensorAgent.refreshSettings();
            return settle(20).then(function () {
              __page.byId['text'].value = 'What is 2+2?';
              __page.byId['send'].dispatch('click');
              return settle(20);
            }).then(function () {
              // A chat that has a turn keeps the level it was held at.
              level = 'high';
              window.TensorAgent.refreshSettings();
              return settle(20);
            }).then(function () {
              __page.byId['text'].value = 'And 3+3?';
              __page.byId['send'].dispatch('click');
              return settle(20);
            }).then(function () {
              return { sent: __page.requests('/api/chat').map(function (c) { return c.body; }) };
            });
            """);

        JsonElement sent = result.GetProperty("sent");
        Assert.Equal(2, sent.GetArrayLength());
        Assert.Equal("medium", sent[0].GetProperty("reasoning_effort").GetString());
        Assert.Equal("medium", sent[1].GetProperty("reasoning_effort").GetString());
    }
}
