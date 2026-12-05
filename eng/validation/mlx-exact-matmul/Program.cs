using System.Diagnostics;
using System.Text.Json;
using TensorSharp;
using TensorSharp.MLX;
using var allocator = new MlxAllocator();
var random = new Random(292);
foreach (var (rows, columns) in new[] { (16, 16384), (512, 16384), (512, 65536) })
{
    const int inner = 128;
    using var x = new Tensor(allocator, DType.Float32, rows, inner);
    using var w = new Tensor(allocator, DType.Float32, inner, columns);
    using var y = new Tensor(allocator, DType.Float32, rows, columns);
    x.SetElementsAsFloat(Enumerable.Range(0, rows * inner).Select(_ => random.NextSingle() - .5f).ToArray());
    w.SetElementsAsFloat(Enumerable.Range(0, inner * columns).Select(_ => random.NextSingle() - .5f).ToArray());
    var times = new Dictionary<string,List<double>> { ["0"]=new(), ["1"]=new() };
    foreach (int iteration in Enumerable.Range(-2, 11))
    foreach (string mode in new[] { "0", "1" })
    {
        Environment.SetEnvironmentVariable("TS_MLX_TILED_EXACT_MATMUL", mode);
        var clock = Stopwatch.StartNew();
        if (!MlxExactOps.TryMatmul(y, x, w)) throw new Exception("Matmul declined");
        float value = y.GetElementAsFloat(0, 0);
        if (!float.IsFinite(value)) throw new Exception("Nonfinite result");
        if (iteration >= 0) times[mode].Add(clock.Elapsed.TotalMilliseconds);
    }
    Console.WriteLine(JsonSerializer.Serialize(new { rows, inner, columns, times, median_ms=times.ToDictionary(x=>x.Key,x=>x.Value.Order().ElementAt(x.Value.Count/2)) }));
}
