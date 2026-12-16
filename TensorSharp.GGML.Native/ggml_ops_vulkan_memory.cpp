// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

// A ggml_vulkan device's room, as TSGgml_DeviceMemoryInfo reports it (ggml_ops_core.cpp): its VRAM heap's VK_EXT_memory_budget
// reading (budget less this process's usage), which counts other processes' allocations (an A40 with 35.1 GB held by another
// process read 12.3 GB of budget left against nvidia-smi's 12.9 GB free).
//
// ggml-vulkan's own report (ggml_backend_vk_get_device_memory) enumerates the instance's physical devices at every call and
// sums every device-local heap: 0.22 ms a query on an A40 against 0.009 ms for the budget query alone on a kept physical
// device, and the 256 MB host-visible BAR heap counted as room the device's buffers are not placed in. The serving path asks
// for the device's room around requests and prompt steps (and the graph builder before a graph's first runs), so this asks
// the driver itself, through a Vulkan instance of its own (the loader opened at run time: nothing more is linked), for the
// physical device whose PCI address ggml-vulkan reports. Anything it cannot resolve - no loader, an integrated device (ggml
// counts its host heaps on purpose), no VK_EXT_pci_bus_info or VK_EXT_memory_budget, no match - stays with ggml's report.

#include "ggml_ops_internal.h"

#if defined(TSG_GGML_USE_VULKAN)

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace tsg
{
    namespace
    {
        struct VulkanMemoryProbe
        {
            bool tried = false;
            VkInstance instance = VK_NULL_HANDLE;
            PFN_vkGetInstanceProcAddr get_proc = nullptr;
            PFN_vkEnumeratePhysicalDevices enumerate = nullptr;
            PFN_vkEnumerateDeviceExtensionProperties extensions = nullptr;
            PFN_vkGetPhysicalDeviceProperties2 properties2 = nullptr;
            PFN_vkGetPhysicalDeviceMemoryProperties2 memory2 = nullptr;
        };

        struct VulkanDevice
        {
            VkPhysicalDevice physical = VK_NULL_HANDLE;   // VK_NULL_HANDLE: ggml's report answers for this device
            std::uint32_t heap = 0;
        };

        std::mutex g_vk_memory_mutex;
        VulkanMemoryProbe g_vk_probe;
        std::unordered_map<ggml_backend_dev_t, VulkanDevice> g_vk_devices;

        void* open_loader()
        {
#if defined(_WIN32)
            return reinterpret_cast<void*>(LoadLibraryA("vulkan-1.dll"));
#else
            void* h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
            return h != nullptr ? h : dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#endif
        }

        PFN_vkGetInstanceProcAddr loader_entry(void* loader)
        {
#if defined(_WIN32)
            return reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(static_cast<HMODULE>(loader), "vkGetInstanceProcAddr"));
#else
            return reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(loader, "vkGetInstanceProcAddr"));
#endif
        }

        // Under g_vk_memory_mutex. The instance lives for the process (the loader stays open with it).
        bool probe_ready()
        {
            VulkanMemoryProbe& p = g_vk_probe;
            if (p.tried) return p.instance != VK_NULL_HANDLE;
            p.tried = true;
            void* loader = open_loader();
            if (loader == nullptr) return false;
            p.get_proc = loader_entry(loader);
            if (p.get_proc == nullptr) return false;
            auto create = reinterpret_cast<PFN_vkCreateInstance>(p.get_proc(VK_NULL_HANDLE, "vkCreateInstance"));
            if (create == nullptr) return false;
            VkApplicationInfo app{};
            app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
            app.pApplicationName = "TensorSharp device memory";
            app.apiVersion = VK_API_VERSION_1_1;   // vkGetPhysicalDevice{Properties,MemoryProperties}2 are core in 1.1
            VkInstanceCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
            info.pApplicationInfo = &app;
            VkInstance instance = VK_NULL_HANDLE;
            if (create(&info, nullptr, &instance) != VK_SUCCESS || instance == VK_NULL_HANDLE) return false;
            p.enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(p.get_proc(instance, "vkEnumeratePhysicalDevices"));
            p.extensions = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
                p.get_proc(instance, "vkEnumerateDeviceExtensionProperties"));
            p.properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(p.get_proc(instance, "vkGetPhysicalDeviceProperties2"));
            p.memory2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
                p.get_proc(instance, "vkGetPhysicalDeviceMemoryProperties2"));
            if (p.enumerate == nullptr || p.extensions == nullptr || p.properties2 == nullptr || p.memory2 == nullptr)
            {
                auto destroy = reinterpret_cast<PFN_vkDestroyInstance>(p.get_proc(instance, "vkDestroyInstance"));
                if (destroy != nullptr) destroy(instance, nullptr);
                return false;
            }
            p.instance = instance;
            return true;
        }

        bool has_extension(VkPhysicalDevice physical, const char* name)
        {
            std::uint32_t n = 0;
            if (g_vk_probe.extensions(physical, nullptr, &n, nullptr) != VK_SUCCESS || n == 0) return false;
            std::vector<VkExtensionProperties> list(n);
            if (g_vk_probe.extensions(physical, nullptr, &n, list.data()) != VK_SUCCESS) return false;
            for (const VkExtensionProperties& e : list)
                if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        }

        // The physical device at ggml's PCI address and its VRAM heap (the largest device-local heap), or VK_NULL_HANDLE.
        VulkanDevice resolve(const char* pci_bus_id)
        {
            VulkanDevice found;
            if (pci_bus_id == nullptr || pci_bus_id[0] == 0 || !probe_ready()) return found;
            std::uint32_t n = 0;
            if (g_vk_probe.enumerate(g_vk_probe.instance, &n, nullptr) != VK_SUCCESS || n == 0) return found;
            std::vector<VkPhysicalDevice> devices(n);
            if (g_vk_probe.enumerate(g_vk_probe.instance, &n, devices.data()) != VK_SUCCESS) return found;
            for (VkPhysicalDevice physical : devices)
            {
                if (!has_extension(physical, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) || !has_extension(physical, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
                    continue;
                VkPhysicalDevicePCIBusInfoPropertiesEXT pci{};
                pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
                VkPhysicalDeviceProperties2 props{};
                props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                props.pNext = &pci;
                g_vk_probe.properties2(physical, &props);
                if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) continue;
                // ggml-vulkan's own spelling of the address (ggml_backend_vk_get_device_pci_id).
                char id[32];
                std::snprintf(id, sizeof(id), "%04x:%02x:%02x.%x", pci.pciDomain, pci.pciBus, pci.pciDevice,
                              static_cast<unsigned>(static_cast<std::uint8_t>(pci.pciFunction)));
                if (std::strcmp(id, pci_bus_id) != 0) continue;
                VkPhysicalDeviceMemoryProperties2 memory{};
                memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
                g_vk_probe.memory2(physical, &memory);
                VkDeviceSize largest = 0;
                for (std::uint32_t h = 0; h < memory.memoryProperties.memoryHeapCount; ++h)
                {
                    const VkMemoryHeap& heap = memory.memoryProperties.memoryHeaps[h];
                    if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 && heap.size > largest)
                    {
                        largest = heap.size;
                        found.heap = h;
                        found.physical = physical;
                    }
                }
                break;
            }
            return found;
        }
    }

    bool try_vulkan_device_memory(ggml_backend_dev_t dev, std::size_t& free_sz, std::size_t& total_sz)
    {
        if (g_backend_type != BACKEND_TYPE_VULKAN || dev == nullptr) return false;
        static const bool s_enabled = [] {
            const char* e = std::getenv("TS_VULKAN_MEMORY_PROBE");
            return !(e != nullptr && e[0] == '0');
        }();
        if (!s_enabled) return false;
        VulkanDevice device;
        {
            std::lock_guard<std::mutex> lock(g_vk_memory_mutex);
            auto it = g_vk_devices.find(dev);
            if (it == g_vk_devices.end())
            {
                ggml_backend_dev_props props{};
                ggml_backend_dev_get_props(dev, &props);
                VulkanDevice resolved;
                if (props.type == GGML_BACKEND_DEVICE_TYPE_GPU) resolved = resolve(props.device_id);
                it = g_vk_devices.emplace(dev, resolved).first;
            }
            device = it->second;
        }
        if (device.physical == VK_NULL_HANDLE) return false;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 memory{};
        memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        memory.pNext = &budget;
        g_vk_probe.memory2(device.physical, &memory);
        if (device.heap >= memory.memoryProperties.memoryHeapCount) return false;
        const VkDeviceSize size = memory.memoryProperties.memoryHeaps[device.heap].size;
        // As ggml-vulkan: a driver may report a budget past the heap's size.
        const VkDeviceSize cap = budget.heapBudget[device.heap] < size ? budget.heapBudget[device.heap] : size;
        const VkDeviceSize used = budget.heapUsage[device.heap];
        total_sz = static_cast<std::size_t>(size);
        free_sz = static_cast<std::size_t>(cap > used ? cap - used : 0);
        return total_sz > 0;
    }
}

#else

namespace tsg
{
    bool try_vulkan_device_memory(ggml_backend_dev_t, std::size_t&, std::size_t&) { return false; }
}

#endif
