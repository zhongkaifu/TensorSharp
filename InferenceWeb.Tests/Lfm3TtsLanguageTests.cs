// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using TensorSharp.Models.Audio;
using TensorSharp.Models.Lfm3;

namespace InferenceWeb.Tests;

/// <summary>
/// LFM3-Omni's TTS prompt without a named language speaks the language the text is written in (by its script; Latin
/// letters keep the template's default, American English), and Chinese text reaches it with its numerals read out as
/// Mandarin says them (the model says digits in Chinese text as noise).
/// </summary>
public sealed class Lfm3TtsLanguageTests
{
    [Theory]
    [InlineData("请用一句话介绍一下北京。", "zh")]
    [InlineData("今天下雨了，我应该带什么？", "zh")]
    [InlineData("我想学习Python编程，应该从哪里开始？", "zh")]
    [InlineData("什么是machine learning？请用简单的话解释。", "zh")]
    [InlineData("臺灣的首都是哪裡？", "zh")]
    [InlineData("日本語のテキストです。", "ja")]
    [InlineData("東京は日本の首都です。", "ja")]
    [InlineData("안녕하세요, 반갑습니다.", "ko")]
    [InlineData("مرحبا بالعالم", "ar")]
    [InlineData("שלום עולם", "he")]
    [InlineData("Καλημέρα κόσμε", "el")]
    [InlineData("What is the capital of France?", null)]
    [InlineData("Quelle est la capitale de la France ?", null)]
    [InlineData("What does 你好 mean?", null)]
    [InlineData("2024-10-01 12:30", null)]
    [InlineData("", null)]
    [InlineData(null, null)]
    public void TheScriptNamesTheLanguage(string? text, string? language)
        => Assert.Equal(language, Lfm3SpeechPrompt.LanguageOfText(text));

    [Fact]
    public void TheTtsPromptSpeaksTheTextsLanguageWhenNoneIsNamed()
    {
        Assert.Contains("Perform TTS in Chinese using a female voice.", Lfm3SpeechPrompt.Tts("北京是中国的首都。"));
        Assert.Contains("Perform TTS in Japanese using a male voice.", Lfm3SpeechPrompt.Tts("東京は日本の首都です。", voice: "male"));
        Assert.Contains("Perform TTS in Korean using a female voice.", Lfm3SpeechPrompt.Tts("안녕하세요"));
        Assert.Contains("Perform TTS in American English using a female voice.", Lfm3SpeechPrompt.Tts("Hello there."));
        // A named language wins, a regional code by its language.
        Assert.Contains("Perform TTS in American English using a female voice.", Lfm3SpeechPrompt.Tts("北京", "en"));
        Assert.Contains("Perform TTS in Chinese using a female voice.", Lfm3SpeechPrompt.Tts("北京", "zh-CN"));
        Assert.Contains("Perform TTS in Klingon using a female voice.", Lfm3SpeechPrompt.Tts("北京", "Klingon"));
    }

    [Fact]
    public void ChineseTextIsGivenToTheTtsPromptWithItsNumeralsReadOut()
    {
        Assert.Equal("二零二四年十月一日是国庆节，我们放假七天。", Lfm3SpeechPrompt.SpokenForm("2024年10月1日是国庆节，我们放假七天。", null));
        Assert.Equal("原价一百九十九元", Lfm3SpeechPrompt.SpokenForm("原价199元", "zh"));
        // English digits are read out too (the TTS says "366 days" as noise), with no language (Latin letters) or en;
        // Chinese text asked for in English, and another Latin-script language, as they are.
        Assert.Equal("A leap year has three hundred sixty-six days.", Lfm3SpeechPrompt.SpokenForm("A leap year has 366 days.", null));
        Assert.Equal("原价199元", Lfm3SpeechPrompt.SpokenForm("原价199元", "en"));
        Assert.Equal("Il a 42 ans.", Lfm3SpeechPrompt.SpokenForm("Il a 42 ans.", "fr"));
    }

    [Theory]
    [InlineData("一年有365天", "一年有三百六十五天")]
    [InlineData("2024年10月1日", "二零二四年十月一日")]
    [InlineData("2024-10-01", "二零二四年十月一日")]
    [InlineData("只要159.2元", "只要一百五十九点二元")]
    [InlineData("下午3:30开会", "下午三点三十分开会")]
    [InlineData("08:05", "八点零五分")]
    [InlineData("12:00", "十二点")]
    [InlineData("增长了50%", "增长了百分之五十")]
    [InlineData("¥199", "一百九十九元")]
    [InlineData("$5", "五美元")]
    [InlineData("约21,000公里", "约两万一千公里")]
    [InlineData("下午2:49", "下午两点四十九分")]
    [InlineData("9:00-17:30营业", "九点到十七点三十分营业")]
    [InlineData("比分3:1", "比分三比一")]
    [InlineData("占1/3，24/7", "占三分之一，二十四/七")]
    [InlineData("2小时，2分钟，2年，2年级，2次，2次方，2000米，200克", "两小时，两分钟，两年，二年级，两次，二次方，两千米，二百克")]
    [InlineData("2026-2027年", "二零二六到二零二七年")]
    [InlineData("95后和00后", "九五后和零零后")]
    [InlineData("$1,234.5，¥3万，€2，US$5，HK$20", "一千二百三十四点五美元，三万元，两欧元，五美元，二十港元")]
    [InlineData("1.5-2.5%", "一点五到百分之二点五")]
    [InlineData("12-5=7，12−5", "十二减五等于七，十二减五")]
    [InlineData("气温-5°C，25℃，90°", "气温负五摄氏度，二十五摄氏度，九十度")]
    [InlineData("气温是-5度", "气温是负五度")]
    [InlineData("订单号是1806，共1806元", "订单号是一八零六，共一千八百零六元")]
    [InlineData("验证码：384756。5月1号1000人", "验证码：三八四七五六。五月一号一千人")]
    [InlineData("拨打010-12345678或138 0013 8000", "拨打零一零，一二三四五六七八或一三八，零零一三，八零零零")]
    [InlineData("+86 138 0013 8000", "八六，一三八，零零一三，八零零零")]
    [InlineData("人口约1,409,670,000人，共8200000000元，$1,234,567,890", "人口约十四亿零九百六十七万人，共八十二亿元，十二亿三千四百五十六万七千八百九十美元")]
    [InlineData("12,000,000,000,000元，卡号6222021234567890", "十二万亿元，卡号六二二二零二一二三四五六七八九零")]
    [InlineData("1920x1080", "一千九百二十乘一千零八十")]
    [InlineData("192.168.1.1", "一百九十二点一百六十八点一点一")]
    [InlineData("1-5天", "一到五天")]
    [InlineData("2个人", "两个人")]
    [InlineData("第2名", "第二名")]
    [InlineData("2月", "二月")]
    [InlineData("10", "十")]
    [InlineData("110", "一百一十")]
    [InlineData("1005", "一千零五")]
    [InlineData("15000", "一万五千")]
    [InlineData("100010000", "一亿零一万")]
    [InlineData("0.5", "零点五")]
    [InlineData("电话13800138000", "电话一三八零零一三八零零零")]
    [InlineData("编号007", "编号零零七")]
    [InlineData("１２３", "一百二十三")]
    [InlineData("没有数字。", "没有数字。")]
    [InlineData("25 元 × 3 = 75 元", "二十五 元 乘 三 等于 七十五 元")]
    [InlineData("1+1=2", "一加一等于二")]
    [InlineData("a != b，x ≈ 3.5", "a 不等于 b，x 约等于 三点五")]
    [InlineData("C++语言", "C++语言")]
    [InlineData("15 - 7 + 3 = 11，3+15-7，3-5=-2，用12 - 5", "十五减七加三 等于 十一，三加十五减七，三减五等于负二，用十二减五")]
    [InlineData("3 - 5天，10:00 - 11:30，10%-20%，20℃-30℃，¥100-¥200", "三到五天，十点到十一点三十分，百分之十到百分之二十，二十摄氏度到三十摄氏度，一百元到二百元")]
    [InlineData("3月-5月，10点-12点，3个月-5个月，第2号—5号", "三月到五月，十点到十二点，三个月到五个月，第二号到五号")]
    [InlineData("气温从-5℃升到3℃，今天-5度，最低-5度，降到-10°C", "气温从负五摄氏度升到三摄氏度，今天负五度，最低负五度，降到负十摄氏度")]
    [InlineData("方案-2，GPT-4", "方案-二，GPT-四")]
    [InlineData("100/4=25，所以100/4是25，24/7，50/50，3/4", "一百除以四等于二十五，所以一百除以四是二十五，二十四/七，五十/五十，四分之三")]
    [InlineData("请拨打110，打120，打100分，打110个电话，拨打12306", "请拨打一一零，打一二零，打一百分，打一百一十个电话，拨打一二三零六")]
    [InlineData("电话021 12345678", "电话零二一，一二三四五六七八")]
    public void ChineseNumeralsAreReadAsMandarinSaysThem(string text, string read)
        => Assert.Equal(read, ChineseNumberReading.Read(text));

    [Theory]
    [InlineData("A leap year has 366 days.", "A leap year has three hundred sixty-six days.")]
    [InlineData("The sum is 42,925.", "The sum is forty-two thousand nine hundred twenty-five.")]
    [InlineData("37 × 43 = 1591", "thirty-seven times forty-three equals one thousand five hundred ninety-one")]
    [InlineData("3 + 8 = 11", "three plus eight equals eleven")]
    [InlineData("Pi is 3.14.", "Pi is three point one four.")]
    [InlineData("February 29th, the 1st and the 22nd", "February twenty-ninth, the first and the twenty-second")]
    [InlineData("It is 18 °C, 50% humidity.", "It is eighteen degrees Celsius, fifty percent humidity.")]
    [InlineData("It fell to -5.", "It fell to minus five.")]
    [InlineData("1,000,000 users", "one million users")]
    [InlineData("Count 1, 2, 3.", "Count one, two, three.")]
    [InlineData("1,2,3", "one, two, three")]
    [InlineData("Thursday, January 21, 2027.", "Thursday, January twenty-first, twenty twenty-seven.")]
    [InlineData("On 2026-12-31 or 1/5/2027", "On December thirty-first, twenty twenty-six or January fifth, twenty twenty-seven")]
    [InlineData("March 3-5, May 2nd, Dec. 25", "March third to fifth, May second, Dec. twenty-fifth")]
    [InlineData("In 1905, since 2007, in 1900 and in March 2010", "In nineteen oh five, since two thousand seven, in nineteen hundred and in March twenty ten")]
    [InlineData("from 1939 to 1945, 1939-1945", "from nineteen thirty-nine to nineteen forty-five, one thousand nine hundred thirty-nine to one thousand nine hundred forty-five")]
    [InlineData("in 1806 cases, in 1999 was", "in one thousand eight hundred six cases, in nineteen ninety-nine was")]
    [InlineData("the 1990s, his 30s, the 2000s, wait 30s", "the nineteen nineties, his thirties, the two thousands, wait thirty s")]
    [InlineData("At 3:05, 3:30 PM, 3:00, 3:00 p.m., 15:00 and 0:00", "At three oh five, three thirty PM, three o'clock, three p.m., fifteen hundred hours and midnight")]
    [InlineData("10am to 5pm, 9:00-17:30", "ten am to five pm, nine o'clock to seventeen thirty")]
    [InlineData("$5.50, $1, $0.99, $1.01, $5-10", "five dollars and fifty cents, one dollar, ninety-nine cents, one dollar and one cent, five dollars to ten")]
    [InlineData("$3.5 million, £2.20, €1,000, ¥8888", "three point five million dollars, two pounds and twenty pence, one thousand euros, eight thousand eight hundred eighty-eight yuan")]
    [InlineData("$5M, $1.2bn, £10k, US$5, HK$20.50", "five million dollars, one point two billion dollars, ten thousand pounds, five US dollars, twenty Hong Kong dollars and fifty cents")]
    [InlineData("１５ or ٣ apples, ٣/٤", "fifteen or three apples, three quarters")]
    [InlineData("1/2, 3/4, 2/3 and 1 1/2 cups, 24/7", "one half, three quarters, two thirds and one and one half cups, twenty-four seven")]
    [InlineData("Call 555-1234 or (555) 123-4567 or 1-800-555-0199", "Call five five five, one two three four or five five five, one two three, four five six seven or one, eight zero zero, five five five, zero one nine nine")]
    [InlineData("300-2000 words, 50-50, 12-5=7, 12 - 5", "three hundred to two thousand words, fifty-fifty, twelve minus five equals seven, twelve minus five")]
    [InlineData("Your order number is 1806. ID: 20261231001, 1000000", "Your order number is one eight zero six. ID: two zero two six one two three one zero zero one, one million")]
    [InlineData("Everything is 50%off today.", "Everything is fifty percent off today.")]
    [InlineData("The score is 3:1, not 10:9.", "The score is three to one, not ten to nine.")]
    [InlineData("5km, 16GB, 4K, 5G, 3x", "five km, sixteen GB, four K, 5G, three x")]
    [InlineData("Version 3.2.1, room 007", "Version three dot two dot one, room zero zero seven")]
    // A dash is "minus" in a sum, else "to".
    [InlineData("10:00 - 11:30, 3 - 5 days, 10% - 20%, 10%–20%", "ten o'clock to eleven thirty, three to five days, ten percent to twenty percent, ten percent to twenty percent")]
    [InlineData("From 1999 - 2003, $5–$10, 21-15", "From nineteen ninety-nine to two thousand three, five dollars to ten dollars, twenty-one to fifteen")]
    [InlineData("15-7+3=11, 15 - 7 + 3, 3+15-7, 20 - 5 - 3", "fifteen minus seven plus three equals eleven, fifteen minus seven plus three, three plus fifteen minus seven, twenty minus five minus three")]
    [InlineData("3-5+ years, 3-5 x 10", "three to five+ years, three to five times ten")]
    [InlineData("−5 °C, –5, 3 − 5 = −2, 3 - 5 = -2", "minus five degrees Celsius, minus five, three minus five equals minus two, three minus five equals minus two")]
    [InlineData("100/4 = 25, 100 / 4 = 25, So 100/4 is 25.", "one hundred divided by four equals twenty-five, one hundred divided by four equals twenty-five, So one hundred over four is twenty-five.")]
    [InlineData("1/2 + 1/4 = 3/4, 120/80, 60/40, 20/20, 9/11", "one half plus one quarter equals three quarters, one hundred twenty over eighty, sixty forty, twenty twenty, nine eleven")]
    [InlineData("You can reach us at 555-1234. 300-2000, call 300-2000", "You can reach us at five five five, one two three four. three hundred to two thousand, call three zero zero, two zero zero zero")]
    [InlineData("Call 911. Dial 110 now. Call 100 people.", "Call nine one one. Dial one one zero now. Call one hundred people.")]
    [InlineData("2 × $5 = $10, $5 + $3", "two times five dollars equals ten dollars, five dollars plus three dollars")]
    [InlineData("5:30pm, 9:00am, 5:30 pm", "five thirty pm, nine am, five thirty pm")]
    [InlineData("20° outside, 90°. 25℃", "twenty degrees outside, ninety degrees. twenty-five degrees Celsius")]
    // Numbers inside words, and text without digits, as they are.
    [InlineData("Use mp3 or x86 in 3D.", "Use mp3 or x86 in 3D.")]
    [InlineData("No digits here.", "No digits here.")]
    [InlineData("Call 1234567890123.", "Call one two three four five six seven eight nine zero one two three.")]
    public void EnglishNumeralsAreReadAsWords(string text, string spoken)
        => Assert.Equal(spoken, EnglishNumberReading.Read(text));
}
