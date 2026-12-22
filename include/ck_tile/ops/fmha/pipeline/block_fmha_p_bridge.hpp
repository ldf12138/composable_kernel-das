// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

namespace fmha_p_bridge {

template <typename T>
CK_TILE_DEVICE uint32_t pack(T low, T high)
{
    return static_cast<uint32_t>(bit_cast<uint16_t>(low)) |
           (static_cast<uint32_t>(bit_cast<uint16_t>(high)) << 16);
}

template <typename T>
CK_TILE_DEVICE void unpack(uint32_t packet, T& low, T& high)
{
    low  = bit_cast<T>(static_cast<uint16_t>(packet));
    high = bit_cast<T>(static_cast<uint16_t>(packet >> 16));
}

// Exchange one bit of the lane index with one bit of the register index.
// Each lane sends only the half of its fragment needed by its partner.
template <int LaneBit, int RegBit, typename T>
CK_TILE_DEVICE void swap_bits(T (&values)[16], int lane)
{
    constexpr int reg_mask = 1 << RegBit;
    constexpr int lane_mask = 1 << LaneBit;
    const bool high_lane = (lane & lane_mask) != 0;
    const int partner = lane ^ lane_mask;

    static_for<0, 4, 1>{}([&](auto i) {
        constexpr int j = decltype(i)::value * 2;
        constexpr int lo0 = (j & (reg_mask - 1)) | ((j & -reg_mask) << 1);
        constexpr int lo1 = ((j + 1) & (reg_mask - 1)) | (((j + 1) & -reg_mask) << 1);
        constexpr int hi0 = lo0 | reg_mask;
        constexpr int hi1 = lo1 | reg_mask;
        const auto lo = pack(values[lo0], values[lo1]);
        const auto hi = pack(values[hi0], values[hi1]);
        const auto other = warp_shuffle(high_lane ? lo : hi, partner);
        unpack(high_lane ? other : lo, values[lo0], values[lo1]);
        unpack(high_lane ? hi : other, values[hi0], values[hi1]);
    });
}

// Basic MMAC stores column bits [n0,n1] in lane bits [4:5] and the remaining
// column bits in registers. PV needs [n4,n5] in the lanes and [n0:n3] in registers.
template <typename T>
CK_TILE_DEVICE void permute(T (&values)[16], int lane)
{
    static_assert(sizeof(T) == 2);
    swap_bits<4, 2>(values, lane);
    swap_bits<5, 3>(values, lane);
    T reordered[16];
    static_for<0, 16, 1>{}([&](auto i) {
        constexpr int source = ((i & 3) << 2) | (i >> 2);
        reordered[i] = values[source];
    });
    static_for<0, 16, 1>{}([&](auto i) { values[i] = reordered[i]; });
}

// gfx938 LitLts: Wave64, 16 rows by 64 columns, with 16 elements per lane.
template <typename T>
CK_TILE_DEVICE void permute_lit_lts(T (&values)[16], int lane)
{
    static_assert(sizeof(T) == 2);
    // Lane bits (low to high): [n0,n1,n2,n3,m2,m3]. Reg: [m0,m1,n4,n5].
    swap_bits<0, 0>(values, lane);
    swap_bits<1, 1>(values, lane);
    swap_bits<2, 2>(values, lane);
    swap_bits<3, 3>(values, lane);
    // Reorder [m0,m1,n4,n5,m2,m3] to PV's [m0,m1,m2,m3,n4,n5].
    const int src = (lane & 3) | ((lane >> 2) & 12) | ((lane << 2) & 48);
    static_for<0, 8, 1>{}([&](auto i) {
        constexpr int j = decltype(i)::value * 2;
        unpack(warp_shuffle(pack(values[j], values[j + 1]), src), values[j], values[j + 1]);
    });
}

} // namespace fmha_p_bridge
} // namespace ck_tile
