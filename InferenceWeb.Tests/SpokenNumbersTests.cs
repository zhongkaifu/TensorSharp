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
    [InlineData("中国有5000年的历史，早在3000年前就有人住，近1000年来更多。", "中国有五千年的历史，早在三千年前就有人住，近一千年来更多。")]
    [InlineData("已有2000年的历史，3000到5000年前，过去1500年。", "已有两千年的历史，三千到五千年前，过去一千五百年。")]
    [InlineData("附近1900年建的教堂，西元前2500年，佛历2500年，近1000年来", "附近一九零零年建的教堂，西元前二五零零年，佛历二五零零年，近一千年来")]
    [InlineData("经历了1900年八国联军侵华，还有2000年的悉尼奥运会，到2300年。", "经历了一九零零年八国联军侵华，还有二零零零年的悉尼奥运会，到二三零零年。")]
    [InlineData("到了2000年，1900年前，公元前2500年，2100年，有1949年的，3000年1月。", "到了二零零零年，一九零零年前，公元前二五零零年，二一零零年，有一九四九年的，三零零零年一月。")]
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
    // A unit's letters and a name in a formula are no words of a language.
    [InlineData("北京今天多云，25°C，东北风3级。", "北京今天多云，二十五摄氏度，东北风三级。")]
    [InlineData("重量，5kg。", "重量，五kg。")]
    [InlineData("所以x=5。", "所以x=五。")]
    [InlineData("It weighs 5 kg, x = 5.", "It weighs five kg, x = five.")]
    [InlineData("25°C and sunny.", "twenty-five degrees Celsius and sunny.")]
    [InlineData("时速120 km/h，很快。", "时速一百二十 km/h，很快。")]
    // What a dash and a slash are is known from what stands beside them.
    [InlineData("15 - 7 + 3 = 11。", "十五减七加三 等于 十一。")]
    [InlineData("It is 15 - 7 + 3 = 11.", "It is fifteen minus seven plus three equals eleven.")]
    [InlineData("从3月-5月，气温10%-20%，今天-5度", "从三月到五月，气温百分之十到百分之二十，今天负五度")]
    [InlineData("It costs $5–$10, or 10%–20% of 100/4 = 25.", "It costs five dollars to ten dollars, or ten percent to twenty percent of one hundred divided by four equals twenty-five.")]
    [InlineData("From 10:00 - 11:30 and 3 - 5 days.", "From ten o'clock to eleven thirty and three to five days.")]
    [InlineData("It was −5 °C, and 3 − 5 = −2.", "It was minus five degrees Celsius, and three minus five equals minus two.")]
    [InlineData("That is 2 × $5 = $10, and 3 x -2 = -6.", "That is two times five dollars equals ten dollars, and three times minus two equals minus six.")]
    [InlineData("所以15-7+3=11，3+5=8。", "所以十五减七加三等于十一，三加五等于八。")]
    [InlineData("It is 15-7+3=11, and 3+5=8.", "It is fifteen minus seven plus three equals eleven, and three plus five equals eight.")]
    [InlineData("It is 10% - 20% off, $5 – $10.", "It is ten percent to twenty percent off, five dollars to ten dollars.")]
    [InlineData("Open 9:00 AM - 5:00 PM, 9am-5pm, 9:30am–5:30pm.", "Open nine AM to five PM, nine am to five pm, nine thirty am to five thirty pm.")]
    [InlineData("It is 5km-10km, or 5 kg - 3 cats.", "It is five km to ten km, or five kg - three cats.")]
    [InlineData("跑5km-10km，约10% - 20%，¥100 - ¥200", "跑五km到十km，约百分之十 到百分之二十，一百元到二百元")]
    [InlineData("从2020至2025年，今天-5到3度，明天-5至-2℃，3 到 5个", "从二零二零至二零二五年，今天负五到三度，明天负五至负二摄氏度，三 到 五个")]
    [InlineData("今晚-5℃~-2℃，明天-5 ~ -2℃。", "今晚负五摄氏度到负二摄氏度，明天负五到负二摄氏度。")]
    [InlineData("It is -5°C~-2°C, or −5 to −2.", "It is minus five degrees Celsius to minus two degrees Celsius, or minus five to minus two.")]
    [InlineData("It takes 2h30m and costs -$5.", "It takes two h thirty m and costs minus five dollars.")]
    [InlineData("风速，3m/s，欠了-¥5", "风速，三m/s，欠了负五元")]
    [InlineData("请打110，或者打021 12345678。", "请打一一零，或者打零二一，一二三四五六七八。")]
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
    [InlineData("It is 2x US", "It is ")]
    [InlineData("It is 2x US$20", "It is two times ")]
    [InlineData("It is 2x USB", "It is two x USB")]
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
            "US$", "HK", "I", " US", "2x US$", "$", "–", "~", "−", " - ", "kg", "km/h", "°", "x=", "100/4", "(", ")", "天", "度", "从", "打", "call ", " C", "~-", " – ", "到", "至", "am", " PM", "km-", "m/s", "y=", "-$", "-¥", "1,234,567,890", "１", "٣", "Es gibt ", " Äpfel", "und ", " le", " the", "号码是", "价格", "元", "万", "January ", " January", "in ", " apples", " million", " p.m.", "am", "s", "th", "km", "the ", "order ", "GPT-", "です", "<strong>", "</strong>", "\n", " to ", "(", ")", "–", "℃", "?",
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
