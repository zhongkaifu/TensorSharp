// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// UniPC multistep for flow matching: diffusers' UniPCMultistepScheduler with use_flow_sigmas=True,
// prediction_type="flow_prediction", solver_order=2, solver_type="bh2", predict_x0=True and lower_order_final=True, restricted
// to that configuration (the sampler the official Wan pipelines use). A predictor-corrector with one model evaluation a step.
// This is the arithmetic of the retired WanUniPCScheduler, in its order: the x0 estimate in float32, the coefficients in
// float64 from the float32 sigmas, each value rounded once to float32.
using System;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace TensorSharp.Models.SharedDiffusion
{
    /// <summary>
    /// UniPC (order 2, bh2) over a flow model's velocity. Each <see cref="Step"/> corrects the current sample with the step's x0
    /// estimate (UniC, from the second step on), then predicts the next sample (UniP). The last step (next sigma 0) is first
    /// order (lower_order_final) and lands on the x0 estimate of its corrected sample. The sampler keeps the sigmas it was
    /// stepped from, the last two x0 estimates and the corrected sample between steps; <see cref="Reset"/> drops them.
    /// </summary>
    public sealed class UniPCFlowSampler : IDiffusionSampler
    {
        private const int Order = 2;
        private const int Block = 4096;

        private readonly List<float> _sigmas = new();
        private readonly float[][] _modelOutputs = new float[Order][];
        private float[] _lastSample;
        private int _lowerOrderNums;
        private int _thisOrder;
        private int _stepIndex;

        public void Reset()
        {
            _sigmas.Clear();
            Array.Clear(_modelOutputs);
            _lastSample = null;
            _lowerOrderNums = 0;
            _thisOrder = 0;
            _stepIndex = 0;
        }

        public unsafe void Step(Span<float> x, ReadOnlySpan<float> velocity, float sigma, float next)
        {
            if (x.Length != velocity.Length)
                throw new ArgumentException($"The velocity has {velocity.Length} values for {x.Length} latent values.", nameof(velocity));
            int i = _stepIndex;
            int n = x.Length;
            _sigmas.Add(sigma);
            var x0 = new float[n];
            var prev = new float[n];
            fixed (float* px = x, pv = velocity)
            {
                IntPtr xs = (IntPtr)px, vs = (IntPtr)pv;
                // flow prediction, predict_x0: x0 = sample - sigma * v
                Blocks(n, (start, end) =>
                {
                    float* s = (float*)xs, v = (float*)vs;
                    for (int j = start; j < end; j++) x0[j] = s[j] - sigma * v[j];
                });

                // The corrected current sample (the sample itself on the first step): a copy, since x is overwritten below.
                float[] current = i > 0 && _lastSample != null ? UniC(x0, _lastSample, n, _thisOrder) : x.ToArray();

                for (int k = 0; k < Order - 1; k++) _modelOutputs[k] = _modelOutputs[k + 1];
                _modelOutputs[Order - 1] = x0;

                int thisOrder = next == 0f ? 1 : Order;                      // lower_order_final
                _thisOrder = Math.Min(thisOrder, _lowerOrderNums + 1);       // multistep warmup
                _lastSample = current;

                UniP(current, prev, _thisOrder, sigma, next);
                if (_lowerOrderNums < Order) _lowerOrderNums++;
                _stepIndex++;
            }
            prev.AsSpan().CopyTo(x);
        }

        private static double Lambda(double sigma)
        {
            double alpha = 1.0 - sigma;
            return Math.Log(alpha) - Math.Log(sigma);
        }

        // exp(x) - 1 with small-x accuracy (.NET has no Math.Expm1).
        private static double Expm1(double x)
        {
            if (Math.Abs(x) < 1e-5) return x + 0.5 * x * x;
            return Math.Exp(x) - 1.0;
        }

        private static void Blocks(int n, Action<int, int> body) =>
            Parallel.For(0, n / Block + 1, blk =>
            {
                int start = blk * Block, end = Math.Min(n, start + Block);
                if (start < end) body(start, end);
            });

        /// <summary>The predictor (UniP, B(h) with bh2): the sample at <paramref name="sigma"/> to the one at
        /// <paramref name="next"/>, written into <paramref name="outp"/>.</summary>
        private void UniP(float[] x, float[] outp, int order, float sigma, float next)
        {
            int i = _stepIndex;
            int n = x.Length;
            double sigmaT = next, sigmaS0 = sigma;
            double alphaT = 1.0 - sigmaT;
            float[] m0 = _modelOutputs[Order - 1];

            if (sigmaT <= 0.0)
            {
                // Limit h -> inf: h_phi_1 = B_h = -1, sigma_t / sigma_s0 = 0: the update is the x0 estimate (order 1 here).
                Array.Copy(m0, outp, n);
                return;
            }

            double h = Lambda(sigmaT) - Lambda(sigmaS0);
            double hh = -h;
            double hPhi1 = Expm1(hh);
            double ratio = sigmaT / sigmaS0;

            if (order >= 2)
            {
                // rk from the older model output; rhos_p = 0.5 for order 2 (diffusers' simplified path).
                double lambdaS1 = Lambda(_sigmas[i - 1]);
                double rk = (lambdaS1 - Lambda(sigmaS0)) / h;
                double bH = Expm1(hh);   // bh2
                float[] m1 = _modelOutputs[Order - 2];
                double c0 = -alphaT * hPhi1;
                double c1 = -alphaT * bH * 0.5 / rk;
                Blocks(n, (start, end) =>
                {
                    for (int j = start; j < end; j++)
                    {
                        double d1 = m1[j] - m0[j];
                        outp[j] = (float)(ratio * x[j] + c0 * m0[j] + c1 * d1);
                    }
                });
            }
            else
            {
                double c0 = -alphaT * hPhi1;
                Blocks(n, (start, end) =>
                {
                    for (int j = start; j < end; j++) outp[j] = (float)(ratio * x[j] + c0 * m0[j]);
                });
            }
        }

        /// <summary>The corrector (UniC, B(h) with bh2): the current sample derived again from the last one with this step's x0
        /// estimate <paramref name="thisX0"/>; <paramref name="lastSample"/> is the sample before the previous predictor.</summary>
        private float[] UniC(float[] thisX0, float[] lastSample, int n, int order)
        {
            int i = _stepIndex;
            double sigmaT = _sigmas[i], sigmaS0 = _sigmas[i - 1];
            double alphaT = 1.0 - sigmaT;
            double h = Lambda(sigmaT) - Lambda(sigmaS0);
            double hh = -h;
            double hPhi1 = Expm1(hh);
            double bH = Expm1(hh);   // bh2
            double ratio = sigmaT / sigmaS0;
            float[] m0 = _modelOutputs[Order - 1];
            var outp = new float[n];

            if (order >= 2 && _modelOutputs[Order - 2] != null)
            {
                double lambdaS1 = Lambda(_sigmas[i - 2]);
                double rk = (lambdaS1 - Lambda(sigmaS0)) / h;

                // rhos_c = solve(R, b) with R = [[1, 1], [rk, 1]] (rows rks^0, rks^1):
                //   b1 = h_phi_1_over := (h_phi_1/hh - 1) / B_h
                //   b2 = ((h_phi_1/hh - 1)/hh - 1/2) * 2 / B_h
                double hPhiK = hPhi1 / hh - 1.0;
                double b1 = hPhiK / bH;
                hPhiK = hPhiK / hh - 1.0 / 2.0;
                double b2 = hPhiK * 2.0 / bH;
                double det = 1.0 - rk;
                double rho0 = (b1 - b2) / det;
                double rho1 = (b2 - rk * b1) / det;

                float[] m1 = _modelOutputs[Order - 2];
                double c0 = -alphaT * hPhi1;
                double cD1 = -alphaT * bH * rho0 / rk;
                double cDt = -alphaT * bH * rho1;
                Blocks(n, (start, end) =>
                {
                    for (int j = start; j < end; j++)
                    {
                        double d1 = m1[j] - m0[j];
                        double d1t = thisX0[j] - m0[j];
                        outp[j] = (float)(ratio * lastSample[j] + c0 * m0[j] + cD1 * d1 + cDt * d1t);
                    }
                });
            }
            else
            {
                // order 1: rhos_c = [0.5]
                double c0 = -alphaT * hPhi1;
                double cDt = -alphaT * bH * 0.5;
                Blocks(n, (start, end) =>
                {
                    for (int j = start; j < end; j++)
                    {
                        double d1t = thisX0[j] - m0[j];
                        outp[j] = (float)(ratio * lastSample[j] + c0 * m0[j] + cDt * d1t);
                    }
                });
            }
            return outp;
        }
    }
}
