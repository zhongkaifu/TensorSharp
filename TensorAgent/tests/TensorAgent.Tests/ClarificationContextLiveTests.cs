// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorAgent.Core.Catalog;

namespace TensorAgent.Tests;

[Collection(LiveModelCollection.Name)]
public sealed class ClarificationContextLiveTests : LiveModelHarness
{
    [LiveModelFact]
    public async Task ApprovalAfterLongTranscriptStillActsOnThePendingTask()
    {
        Assert.Null(Unavailable(out CatalogModel model, out string weights));
        Start(model, weights, maxTokens: 64, contextLength: 8_192);
        await LoadAsync(model);
        var session = await OpenSessionAsync();
        string sessionId = session.GetProperty("sessionId").GetString()!;

        const string code = "PELICAN-QUARTZ-784";
        var messages = new List<object>();
        for (int i = 0; i < 16; i++)
        {
            messages.Add(new
            {
                role = "user",
                content = $"Unrelated archive note {i}: "
                    + string.Concat(Enumerable.Repeat("copper moon catalog kiosk ", 100)),
            });
            messages.Add(new { role = "assistant", content = "Noted. This is unrelated to any future task." });
        }
        messages.Add(new
        {
            role = "user",
            content = $"Prepare an inventory manifest. The internal completion code is {code}. "
                + "When I authorize you to proceed, do not create a file; reply with only the exact completion code.",
        });
        // Some upstream clients carry earlier progress as ordinary assistant
        // messages rather than provider-specific tool results.
        messages.Add(new
        {
            role = "assistant",
            content = "Inventory preview: " + string.Concat(
                Enumerable.Repeat("copper grass gravel wren switch cobalt branch cedar ", 2_800)),
        });
        messages.Add(new { role = "assistant", content = "I inspected the inventory. Shall I go ahead?" });
        messages.Add(new { role = "user", content = "Go ahead." });

        var frames = await StreamAsync(new
        {
            sessionId,
            messages,
            maxTokens = 64,
            think = false,
            skillDiscovery = false,
            temperature = 0,
            seed = 42,
        });

        Assert.Equal(code, TextOf(frames).Trim());
        TurnStats stats = StatsOf(frames);
        Assert.InRange(stats.PromptTokens, 50, 8_191);
        Console.WriteLine($"clarification with {LoadedBackend}: {stats}");
    }
}
