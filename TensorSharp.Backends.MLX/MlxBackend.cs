using System;
using System.Reflection;
using System.Threading;

namespace TensorSharp.MLX
{
    public static class MlxBackend
    {
        private static int registered;

        public static bool IsAvailable()
        {
            return MlxNative.IsAvailable();
        }

        public static void Register()
        {
            if (Interlocked.Exchange(ref registered, 1) != 0)
                return;

            OpRegistry.RegisterAssembly(Assembly.GetExecutingAssembly());
            MlxFallbackOps.Register();
        }

        public static void EnsureAvailable(int deviceId = 0)
        {
            if (!IsAvailable())
            {
                throw new PlatformNotSupportedException(
                    "MLX backend is not available. Install or copy libmlxc into the app directory, " +
                    "set TENSORSHARP_MLX_LIBRARY to the libmlxc path, or set TENSORSHARP_MLX_LIBRARY_DIR to a directory containing libmlxc.");
            }

            MlxNative.EnsureGpuDevice(deviceId);
        }

        public static MlxMemorySnapshot GetMemorySnapshot()
        {
            return MlxNative.GetMemorySnapshot();
        }

        /// <summary>Waits for queued work and submitted kernels on the current MLX device's default stream. An owner calls
        /// this after retiring its graphs and device copies, before freeing host memory wrapped by MLX. Other models' live
        /// arrays and cached weights are preserved.</summary>
        public static void Synchronize()
        {
            MlxNative.Synchronize();
        }

        public static void ClearCache()
        {
            MlxNative.ClearCache();
        }
    }
}
