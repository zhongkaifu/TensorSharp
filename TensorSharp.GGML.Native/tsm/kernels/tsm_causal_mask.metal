// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

struct TsmCausalMaskArgs {
    uint width;
    uint start;
    uint floor;
    uint block_size;
};

// Coalesced vectors for aligned rows, with an unaligned path for arbitrary mask widths.
kernel void tsm_causal_mask_f16(device ushort* mask [[buffer(0)]],
                               constant TsmCausalMaskArgs& args [[buffer(1)]],
                               uint2 cell [[thread_position_in_grid]])
{
    const uint column = cell.x * 4;
    const uint end = args.start + cell.y + 1;
    const uint open = args.block_size == 1 ? end : end / args.block_size;
    const uint4 indices = column + uint4(0, 1, 2, 3);
    const ushort4 mask_bits = select(ushort4(0xfc00), ushort4(0), (indices >= args.floor) & (indices < open));
    device ushort* row = mask + ulong(cell.y) * args.width;
    if (args.width % 4 == 0) {
        reinterpret_cast<device ushort4*>(row)[cell.x] = mask_bits;
    } else {
        for (uint i = 0; i < 4 && column + i < args.width; i++)
            row[column + i] = mask_bits[i];
    }
}
