using System;
using System.Threading;

namespace TensorSharp.MLX
{
    // Compiled (fused) activation kernels. Each one wraps a small graph of
    // MLX ops in mlx_compile so MLX collapses the chain into a single Metal
    // kernel and avoids materializing intermediates. Mirrors the pattern
    // used in ollama/x/mlxrunner/mlx/act.go.
    //
    // Each kernel is lazily compiled on first use under a guard so the
    // initialization is thread-safe. The compiled closure is then reused for
    // the lifetime of the process — MLX caches per (shape, dtype) tuple
    // internally when the closure is non-shapeless, or specializes once when
    // shapeless. We use shapeless because the FFN tile shapes vary per
    // sequence length during prefill.
    internal static class MlxCompiledOps
    {
        private static MlxNative.CompiledClosure siluClosure;
        private static MlxNative.CompiledClosure geluTanhClosure;
        private static MlxNative.CompiledClosure swiGluClosure;
        private static MlxNative.CompiledClosure geGluClosure;
        private static MlxNative.CompiledClosure sigmoidMulClosure;
        private static readonly object initLock = new();

        private static MlxNative.CompiledClosure EnsureCompiled(ref MlxNative.CompiledClosure slot, MlxNative.TraceFunc trace)
        {
            // Double-checked locking: the read after the lock catches the case
            // where two callers raced into EnsureCompiled.
            var existing = Volatile.Read(ref slot);
            if (existing != null) return existing;

            lock (initLock)
            {
                existing = Volatile.Read(ref slot);
                if (existing != null) return existing;
                var fresh = MlxNative.NewClosure(trace, shapeless: true);
                Volatile.Write(ref slot, fresh);
                return fresh;
            }
        }

        // silu(x) = x * sigmoid(x). One fused kernel instead of two-op chain.
        public static MlxNative.MlxArray SiLU(MlxNative.MlxArray x)
        {
            var c = EnsureCompiled(ref siluClosure, inputs =>
            {
                MlxNative.MlxArray inp = inputs[0];
                MlxNative.MlxArray sig = MlxNative.Unary(MlxNative.MlxUnaryOp.Sigmoid, inp);
                try
                {
                    MlxNative.MlxArray result = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, inp, sig);
                    return new[] { result };
                }
                finally
                {
                    MlxNative.FreeArray(sig);
                }
            });
            return MlxNative.ApplyClosure1(c, x);
        }

        // GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        // Currently produced eagerly via 13 op calls; once compiled, MLX
        // fuses into a single kernel.
        public static MlxNative.MlxArray GeluTanh(MlxNative.MlxArray x)
        {
            var c = EnsureCompiled(ref geluTanhClosure, inputs => new[] { GeluTanhTrace(inputs[0]) });
            return MlxNative.ApplyClosure1(c, x);
        }

        private static MlxNative.MlxArray GeluTanhTrace(MlxNative.MlxArray input)
        {
            // Allocate scalars inside the trace so they participate in the
            // compiled graph. The MLX compiler folds them as constants.
            MlxNative.MlxArray coeffCubic = default;
            MlxNative.MlxArray coeffInner = default;
            MlxNative.MlxArray one = default;
            MlxNative.MlxArray half = default;
            MlxNative.MlxArray squared = default;
            MlxNative.MlxArray cubed = default;
            MlxNative.MlxArray scaledCubic = default;
            MlxNative.MlxArray inner = default;
            MlxNative.MlxArray scaledInner = default;
            MlxNative.MlxArray tanh = default;
            MlxNative.MlxArray onePlusTanh = default;
            MlxNative.MlxArray halfInput = default;
            try
            {
                coeffCubic = MlxNative.NewScalar(0.044715f);
                coeffInner = MlxNative.NewScalar(0.7978845608f);
                one = MlxNative.NewScalar(1.0f);
                half = MlxNative.NewScalar(0.5f);

                squared = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, input, input);
                cubed = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, squared, input);
                scaledCubic = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, cubed, coeffCubic);
                inner = MlxNative.Binary(MlxNative.MlxBinaryOp.Add, input, scaledCubic);
                scaledInner = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, inner, coeffInner);
                tanh = MlxNative.Unary(MlxNative.MlxUnaryOp.Tanh, scaledInner);
                onePlusTanh = MlxNative.Binary(MlxNative.MlxBinaryOp.Add, one, tanh);
                halfInput = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, input, half);
                return MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, halfInput, onePlusTanh);
            }
            finally
            {
                MlxNative.FreeArray(coeffCubic);
                MlxNative.FreeArray(coeffInner);
                MlxNative.FreeArray(one);
                MlxNative.FreeArray(half);
                MlxNative.FreeArray(squared);
                MlxNative.FreeArray(cubed);
                MlxNative.FreeArray(scaledCubic);
                MlxNative.FreeArray(inner);
                MlxNative.FreeArray(scaledInner);
                MlxNative.FreeArray(tanh);
                MlxNative.FreeArray(onePlusTanh);
                MlxNative.FreeArray(halfInput);
            }
        }

        // SwiGLU = silu(gate) * up. The common LLaMA/Qwen FFN activation.
        public static MlxNative.MlxArray SwiGLU(MlxNative.MlxArray gate, MlxNative.MlxArray up)
        {
            var c = EnsureCompiled(ref swiGluClosure, inputs =>
            {
                MlxNative.MlxArray g = inputs[0];
                MlxNative.MlxArray u = inputs[1];
                MlxNative.MlxArray sig = MlxNative.Unary(MlxNative.MlxUnaryOp.Sigmoid, g);
                MlxNative.MlxArray silu = default;
                try
                {
                    silu = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, g, sig);
                    MlxNative.MlxArray result = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, silu, u);
                    return new[] { result };
                }
                finally
                {
                    MlxNative.FreeArray(sig);
                    MlxNative.FreeArray(silu);
                }
            });
            return MlxNative.ApplyClosure2(c, gate, up);
        }

        // GeGLU = gelu(gate) * up. Used by Gemma family MLP and MoE paths.
        public static MlxNative.MlxArray GeGLU(MlxNative.MlxArray gate, MlxNative.MlxArray up)
        {
            var c = EnsureCompiled(ref geGluClosure, inputs =>
            {
                MlxNative.MlxArray g = inputs[0];
                MlxNative.MlxArray u = inputs[1];
                MlxNative.MlxArray gelu = GeluTanhTrace(g);
                try
                {
                    MlxNative.MlxArray result = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, gelu, u);
                    return new[] { result };
                }
                finally
                {
                    MlxNative.FreeArray(gelu);
                }
            });
            return MlxNative.ApplyClosure2(c, gate, up);
        }

        // SigmoidMul = x * sigmoid(gate). Variant used by some attention
        // gating paths.
        public static MlxNative.MlxArray SigmoidMul(MlxNative.MlxArray x, MlxNative.MlxArray gate)
        {
            var c = EnsureCompiled(ref sigmoidMulClosure, inputs =>
            {
                MlxNative.MlxArray xi = inputs[0];
                MlxNative.MlxArray gi = inputs[1];
                MlxNative.MlxArray sig = MlxNative.Unary(MlxNative.MlxUnaryOp.Sigmoid, gi);
                try
                {
                    MlxNative.MlxArray result = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, xi, sig);
                    return new[] { result };
                }
                finally
                {
                    MlxNative.FreeArray(sig);
                }
            });
            return MlxNative.ApplyClosure2(c, x, gate);
        }

    }
}
