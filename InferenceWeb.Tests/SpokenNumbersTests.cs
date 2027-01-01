// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using TensorSharp.Models.Audio;

namespace InferenceWeb.Tests;

/// <summary>The numbers of a reply put into words while the reply is being written.</summary>
public sealed class SpokenNumbersTests
{
    [Theory]
    [InlineData("300打八折是240，再减20就是220元。", "三百打八折是二百四十，再减二十就是二百二十元。")]
    [InlineData("所以答案是2027年4月10日。", "所以答案是二零二七年四月十日。")]
    [InlineData("现在是下午2:49。", "现在是下午两点四十九分。")]
    [InlineData("327 × 48 = 15,696。", "三百二十七 乘 四十八 等于 一万五千六百九十六。")]
    [InlineData("12 minus 5 plus 8 is 15.", "twelve minus five plus eight is fifteen.")]
    [InlineData("So the answer is Thursday, January 21, 2027.", "So the answer is Thursday, January twenty-first, twenty twenty-seven.")]
    [InlineData("The meeting is at 3:00 p.m. on March 5.", "The meeting is at three p.m. on March fifth.")]
    [InlineData("3 x 4 = 12, and $3.5 million is a lot.", "three times four equals twelve, and three point five million dollars is a lot.")]
    // Each as the words beside it.
    [InlineData("你可以说 I have 3 apples，一共3个。", "你可以说 I have three apples，一共三个。")]
    [InlineData("I was born in 1990，对吧？2个人。", "I was born in nineteen ninety，对吧？两个人。")]
    [InlineData("iPhone 15 Pro比iPhone 14的价格高1000元。", "iPhone fifteen Pro比iPhone 十四的价格高一千元。")]
    [InlineData("大约5GB，用GPT-4处理MP3。", "大约五GB，用GPT-四处理MP三。")]
    [InlineData("3 x 4 = 12个", "三乘四 等于 十二个")]
    [InlineData("他<strong>240</strong>元，<strong>15</strong> dollars", "他<strong>二百四十</strong>元，<strong>fifteen</strong> dollars")]
    // By itself between two marks: as what is before it, or else behind it.
    [InlineData("价格：15。", "价格：十五。")]
    [InlineData("1. 打开设置\n2. 点击", "一. 打开设置\n二. 点击")]
    [InlineData("1. Open it.\n2. Click.", "one. Open it.\ntwo. Click.")]
    [InlineData("US$5大约是36.5元，HK$20是18元。", "五美元大约是三十六点五元，二十港元是十八元。")]
    [InlineData("It costs US$5 in the US, or HK$39.", "It costs five US dollars in the US, or thirty-nine Hong Kong dollars.")]
    [InlineData("１５个人，iPhone １５ Pro，٣ apples", "十五个人，iPhone fifteen Pro，three apples")]
    // Another language's stay as they are, also where it is written in Latin letters.
    [InlineData("Es gibt 3 Äpfel und 15 Birnen.", "Es gibt 3 Äpfel und 15 Birnen.")]
    [InlineData("12 minus 5 ist 7.", "twelve minus 5 ist 7.")]
    [InlineData("Il y a 3 pommes.", "Il y a 3 pommes.")]
    [InlineData("Son las 3:30 de la tarde.", "Son las 3:30 de la tarde.")]
    [InlineData("Você tem 15 minutos.", "Você tem 15 minutos.")]
    [InlineData("UN Resolution 15, IL 60601", "UN Resolution fifteen, IL sixty thousand six hundred one")]
    [InlineData("The café has 15 seats.", "The café has fifteen seats.")]
    [InlineData("今日は12月31日です。", "今日は12月31日です。")]
    [InlineData("2027年です。", "2027年です。")]
    [InlineData("지금은 3시입니다.", "지금은 3시입니다.")]
    [InlineData("Сейчас 15 часов.", "Сейчас 15 часов.")]
    [InlineData("没有数字，a = b！", "没有数字，a = b！")]
    public void NumbersAreReadAsTheWordsAroundThem(string text, string spoken)
    {
        Assert.Equal(spoken, new SpokenNumbers(null).Read(text, final: true));
        for (int n = 1; n < text.Length; n++)
            if (text.LastIndexOf('<', n - 1) <= text.LastIndexOf('>', n - 1)) Assert.StartsWith(new SpokenNumbers(null).Read(text[..n], final: false), spoken, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("15.", null, "十五.")]
    [InlineData("15.", "zh-CN", "十五.")]
    [InlineData("15.", "en", "fifteen.")]
    [InlineData("15.", "ja", "15.")]
    [InlineData("Il y a 3 pommes.", "fr", "Il y a 3 pommes.")]
    [InlineData("There are 3.", "zh", "There are three.")]
    [InlineData("Berlin hat 3 Kinos.", "de", "Berlin hat 3 Kinos.")]
    [InlineData("There are 3.", "fr", "There are three.")]
    [InlineData("約3万人", "ja", "約3万人")]
    public void ANumberByItselfIsReadInTheLanguageAskedFor(string text, string language, string spoken) => Assert.Equal(spoken, new SpokenNumbers(language).Read(text, final: true));

    /// <summary>What is held back of a text that goes on, and what is not.</summary>
    [Theory]
    [InlineData("一共15", "一共")]
    [InlineData("一共15,6", "一共")]
    [InlineData("一共15个", "一共")]
    [InlineData("一共15个人", "一共十五个人")]
    [InlineData("一共15，", "一共十五，")]
    [InlineData("那是-5", "那是")]
    [InlineData("It is $3.5", "It is ")]
    [InlineData("It is $3.5 mill", "It is ")]
    [InlineData("It is $3.5 million ", "It is three point five million dollars ")]
    [InlineData("It is 15.", "It is ")]
    [InlineData("It is 15. ", "It is fifteen. ")]
    [InlineData("3 x 4", "")]
    [InlineData("We do 3 x 4", "We do three times ")]
    [InlineData("It costs US", "It costs ")]
    [InlineData("It costs US$5", "It costs ")]
    [InlineData("In the US ", "In the US ")]
    [InlineData("In the USA", "In the USA")]
    [InlineData("15。", "")]
    [InlineData("15。好的", "十五。好的")]
    [InlineData("1，2，3，4，5，6，", "")]
    [InlineData("1，2，3，4，5，6，7", "一，")]
    public void WhatMoreTextCouldChangeIsHeldBack(string text, string soFar) => Assert.Equal(soFar, new SpokenNumbers(null).Read(text, final: false));

    /// <summary>A count, which has no words: where the conversation's language is known it is said as it comes.</summary>
    [Theory]
    [InlineData("1，2", "zh", "")]
    [InlineData("1，2，", "zh", "一，")]
    [InlineData("1,", "en", "")]
    [InlineData("1, 2", "en", "one, ")]
    [InlineData("1. Open", "zh", "")]
    [InlineData("1. Open it", "zh", "one. Open it")]
    public void ACountDoesNotWaitForItsEnd(string text, string language, string soFar) => Assert.Equal(soFar, new SpokenNumbers(language).Read(text, final: false));

    [Fact]
    public void WhatIsReadOnlyGrows()
    {
        string[] bits =
        {
            "1", "2", "15", "2027", "300", "0", ",", ".", ":", "-", "/", " ", " ", "，", "。", "年", "月", "日", "个", "小时", "分之", "%", "$", "¥", "°C", " x ", "×", "=", " = ", "+", "!", "!=", "第",
            "US$", "HK", "I", " US", "$", "1,234,567,890", "１", "٣", "Es gibt ", " Äpfel", "und ", " le", " the", "号码是", "价格", "元", "万", "January ", " January", "in ", " apples", " million", " p.m.", "am", "s", "th", "km", "the ", "order ", "GPT-", "です", "<strong>", "</strong>", "\n", " to ", "(", ")", "–", "℃", "?",
        };
        var rng = new Random(11);
        for (int i = 0; i < 40_000; i++)
        {
            var numbers = new SpokenNumbers(i % 3 == 0 ? null : i % 3 == 1 ? "zh" : "en");
            string text = "", last = "";
            for (int left = rng.Next(1, 12); left >= 0; left--)
            {
                // A tag comes whole, all else a character at a time; at last the text has ended.
                string bit = left == 0 ? "" : bits[rng.Next(bits.Length)];
                foreach (string more in bit.StartsWith('<') || left == 0 ? new[] { bit } : bit.Select(c => c.ToString()))
                {
                    text += more;
                    string now = numbers.Read(text, final: left == 0);
                    Assert.True(now.StartsWith(last, StringComparison.Ordinal), $"'{text}': '{last}' then '{now}'");
                    last = now;
                }
            }
        }
    }
}
