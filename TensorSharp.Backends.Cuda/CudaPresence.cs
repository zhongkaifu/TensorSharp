using System;
using System.Runtime.InteropServices;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// What one look at the machine's CUDA driver found, for a host that chooses its backend when none is named
    /// (TensorSharp.Models.AutomaticBackend): whether the driver library is installed, how many devices it reports, how many
    /// of them TensorSharp's CUDA builds run on (<see cref="CudaRequirements"/>: a CUDA 13 driver, compute capability 7.5 or
    /// newer), the first usable device's name, and why none is usable when that is the case. A plain record, so the choice
    /// is tested over made-up readings without a GPU.
    /// </summary>
    /// <param name="DriverFound">The driver library (libcuda.so.1, nvcuda.dll) loads.</param>
    /// <param name="DeviceCount">Devices the driver reports (0 when cuInit reports none).</param>
    /// <param name="UsableDeviceCount">Devices that meet <see cref="CudaRequirements"/> under this driver.</param>
    /// <param name="DeviceName">The first usable device (or, with none usable, the first device): "NVIDIA RTX A5000".</param>
    /// <param name="UnusableReason">Why no device is usable although some exist (an old driver, an old GPU); null otherwise.</param>
    public sealed record CudaPresence(bool DriverFound, int DeviceCount, int UsableDeviceCount, string DeviceName, string UnusableReason)
    {
        /// <summary>No CUDA driver on this machine.</summary>
        public static CudaPresence NoDriver { get; } = new(false, 0, 0, null, null);

        /// <summary>
        /// Read the driver: load it, initialize it and walk its devices. A missing driver library or a driver that reports no
        /// device is an answer, not an error; any other failure of a driver call throws <see cref="CudaException"/>, which the
        /// caller reports. Initializes the CUDA driver (cuInit), not any GGML device.
        /// </summary>
        public static CudaPresence Probe()
        {
            string driverName = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "nvcuda.dll" : "libcuda.so.1";
            if (!NativeLibrary.TryLoad(driverName, out IntPtr handle))
                return NoDriver;
            NativeLibrary.Free(handle);

            CudaLibraryResolver.Register();
            int init = CudaDriverApi.cuInit(0);
            if (init == CudaErrorNoDevice)
                return new CudaPresence(true, 0, 0, null, null);
            init.ThrowOnError();
            CudaDriverApi.cuDriverGetVersion(out int driverVersion).ThrowOnError();
            CudaDriverApi.cuDeviceGetCount(out int count).ThrowOnError();

            string driverReason = CudaRequirements.DescribeUnsupportedDriver(driverVersion);
            int usable = 0;
            string firstName = null, firstUsable = null, deviceReason = null;
            for (int ordinal = 0; ordinal < count; ordinal++)
            {
                CudaDevice device = CudaDevice.GetDevice(ordinal);
                firstName ??= device.Name;
                string reason = CudaRequirements.DescribeUnsupportedDevice(
                    device.ComputeCapabilityMajor, device.ComputeCapabilityMinor, device.Name);
                if (reason != null)
                {
                    deviceReason ??= reason;
                    continue;
                }
                if (driverReason == null)
                {
                    usable++;
                    firstUsable ??= device.Name;
                }
            }

            string unusable = count == 0 || usable > 0 ? null : driverReason ?? deviceReason;
            return new CudaPresence(true, count, usable, firstUsable ?? firstName, unusable);
        }

        /// <summary>CUDA_ERROR_NO_DEVICE: the driver is installed and sees no CUDA device.</summary>
        private const int CudaErrorNoDevice = 100;
    }
}
