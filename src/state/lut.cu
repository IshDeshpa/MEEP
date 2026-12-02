#include "lut.hpp"
#include "state.hpp"
#include "extra/check.hpp"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <cuda_runtime.h>
#include <fstream>
#include <filesystem>
#include <vector>

// Face encoding: material IDs in top-left, top-right, bottom-left, bottom-right order.
LUT::LUT(const char* f) : d_lut(nullptr), d_age_lut(nullptr), symmetry(false), age(false) {
    std::filesystem::path path(f);

    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("LUT file does not exist: " + path.string());
    }

    const auto file_bytes = std::filesystem::file_size(path);

    if (file_bytes == FACE_LUT_SIZE) {
        age = false;
        symmetry = false;
    } else if (file_bytes == SYMMETRY_LUT_SIZE) {
        age = false;
        symmetry = true;
    } else if (file_bytes == AGE_FACE_LUT_SIZE) {
        age = true;
        symmetry = false;
    } else if (file_bytes == AGE_SYMMETRY_LUT_SIZE) {
        age = true;
        symmetry = true;
    } else {
        throw std::runtime_error(
            "LUT file has incorrect size: " + path.string());
    }

    if (age != (MEEP_FEATURE_AGE != 0)) {
        throw std::runtime_error(
            "LUT age format does not match this build's AGE setting");
    }

    if (symmetry != (MEEP_FEATURE_SYMMETRY != 0)) {
        throw std::runtime_error(
            "LUT symmetry format does not match this build's SYM setting");
    }

    const std::size_t bytes =
        static_cast<std::size_t>(file_bytes);

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(
            "Failed to open LUT file: " + path.string());
    }

    std::vector<char> host_data(bytes);

    if (!file.read(host_data.data(),
                   static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error(
            "Failed to read LUT file: " + path.string());
    }

    try {
        if (age) {
            CUDA_CHECK(cudaMalloc(&d_age_lut, bytes));
            CUDA_CHECK(cudaMemcpy(
                d_age_lut, host_data.data(), bytes,
                cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMalloc(&d_lut, bytes));
            CUDA_CHECK(cudaMemcpy(
                d_lut, host_data.data(), bytes,
                cudaMemcpyHostToDevice));
        }
    } catch (...) {
        if (d_lut) cudaFree(d_lut);
        if (d_age_lut) cudaFree(d_age_lut);

        d_lut = nullptr;
        d_age_lut = nullptr;
        throw;
    }
}

LUT::~LUT() {
    if (d_lut) cudaFree(d_lut);
    if (d_age_lut) cudaFree(d_age_lut);
}

DeviceLUTView LUT::deviceView() const {
    return {d_lut, symmetry, d_age_lut, age};
}

MEEP_HOST_DEVICE
FaceETile DeviceLUTView::lookup(FaceETile index) {
    // Preserve the naive direct lookup.
    #if !MEEP_FEATURE_SYMMETRY
        return lut[index];
    #else

    constexpr unsigned mask = LUT_ELEMENT_COUNT - 1;
    constexpr unsigned bits = ELEMENT_ID_BITS;

    const unsigned a = (index >> (3 * bits)) & mask;
    const unsigned b = (index >> (2 * bits)) & mask;
    const unsigned c = (index >> bits) & mask;
    const unsigned d = index & mask;

    unsigned left = a * LUT_ELEMENT_COUNT + c;
    unsigned right = b * LUT_ELEMENT_COUNT + d;

    const bool was_mirrored = left > right;

    if (was_mirrored) {
        const unsigned temp = left;
        left = right;
        right = temp;
    }

    // Same compact indexing formula as Python.
    const unsigned compact_index =
        right * (right + 1) / 2 + left;

    const FaceETile output = lut[compact_index];

    if (!was_mirrored) {
        return output;
    }

    // Swap the columns to restore the original orientation.
    return static_cast<FaceETile>(
        ((output & cell0) >> bits) |
        ((output & cell1) << bits) |
        ((output & cell2) >> bits) |
        ((output & cell3) << bits)
    );
    #endif
}

#if MEEP_FEATURE_AGE

MEEP_HOST_DEVICE
AgeLUTEntry DeviceLUTView::lookupAge(FaceETile index) {
    // Full age-enabled table: direct lookup.
    #if !MEEP_FEATURE_SYMMETRY
        return age_lut[index];
    #else
    constexpr unsigned mask = LUT_ELEMENT_COUNT - 1;
    constexpr unsigned bits = ELEMENT_ID_BITS;

    const unsigned a = (index >> (3 * bits)) & mask;
    const unsigned b = (index >> (2 * bits)) & mask;
    const unsigned c = (index >> bits) & mask;
    const unsigned d = index & mask;

    unsigned left = a * LUT_ELEMENT_COUNT + c;
    unsigned right = b * LUT_ELEMENT_COUNT + d;

    const bool was_mirrored = left > right;

    if (was_mirrored) {
        const unsigned temp = left;
        left = right;
        right = temp;
    }

    const unsigned compact_index =
        right * (right + 1) / 2 + left;

    const AgeLUTEntry entry = age_lut[compact_index];

    if (!was_mirrored) {
        return entry;
    }

    // Restore the output elements' orientation.
    const FaceETile elements = static_cast<FaceETile>(entry);

    const FaceETile mirrored_elements =
        static_cast<FaceETile>(
            ((elements & cell0) >> bits) |
            ((elements & cell1) << bits) |
            ((elements & cell2) >> bits) |
            ((elements & cell3) << bits)
        );

    const AgeLUTEntry origins = entry >> FACE_ELEMENT_BITS;
    AgeLUTEntry mirrored_origins = 0;

    for (unsigned position = 0;
         position < CELLS_PER_FACE; ++position) {
        // Reflection swaps positions 0↔1 and 2↔3.
        const unsigned mirrored_position = position ^ 1u;

        unsigned origin =
            (origins >> (mirrored_position * ORIGIN_BITS))
            & ORIGIN_MASK;

        // Input-origin positions must also be reflected.
        // The reset code remains unchanged.
        if (origin != RESET_ORIGIN_CODE) {
            origin ^= 1u;
        }

        mirrored_origins |=
            AgeLUTEntry{origin} << (position * ORIGIN_BITS);
    }

    return AgeLUTEntry{mirrored_elements}
         | (mirrored_origins << FACE_ELEMENT_BITS);
    #endif
}

#endif

__host__ __device__
FaceETile packFace(const CubeTile& tile, unsigned tl, unsigned tr,
                   unsigned bl, unsigned br) {
    return static_cast<FaceETile>(
        (static_cast<unsigned>(tile.cells[tl].elem) << 12) |
        (static_cast<unsigned>(tile.cells[tr].elem) <<  8) |
        (static_cast<unsigned>(tile.cells[bl].elem) <<  4) |
         static_cast<unsigned>(tile.cells[br].elem));
}

__host__ __device__
void unpackFace(FaceETile face, CubeTile& tile, unsigned tl, unsigned tr,
                 unsigned bl, unsigned br) {
    tile.cells[tl].elem = static_cast<Element>((face >> 12) & 0xF);
    tile.cells[tr].elem = static_cast<Element>((face >>  8) & 0xF);
    tile.cells[bl].elem = static_cast<Element>((face >>  4) & 0xF);
    tile.cells[br].elem = static_cast<Element>( face        & 0xF);
}

#if MEEP_FEATURE_AGE

MEEP_HOST_DEVICE
void unpackAgeFace(
    AgeLUTEntry entry,
    const CubeTile& input,
    CubeTile& output,
    unsigned tl, unsigned tr,
    unsigned bl, unsigned br) {

    const unsigned positions[CELLS_PER_FACE] = {
        tl, tr, bl, br
    };

    // Snapshot the input cells before writing any outputs.
    const Cell originals[CELLS_PER_FACE] = {
        input.cells[tl],
        input.cells[tr],
        input.cells[bl],
        input.cells[br]
    };

    constexpr unsigned element_mask = LUT_ELEMENT_COUNT - 1;

    for (unsigned position = 0;
         position < CELLS_PER_FACE; ++position) {

        // Elements are packed top-left first, in the highest nibble.
        const unsigned element_shift =
            (CELLS_PER_FACE - 1 - position) * ELEMENT_ID_BITS;

        const unsigned element =
            (entry >> element_shift) & element_mask;

        // Origins are packed position 0 first, in the lowest metadata bits.
        const unsigned origin_shift =
            FACE_ELEMENT_BITS + position * ORIGIN_BITS;

        const unsigned origin =
            (entry >> origin_shift) & ORIGIN_MASK;

        Cell& destination = output.cells[positions[position]];

        destination.elem = static_cast<Element>(element);

        if (origin == RESET_ORIGIN_CODE) {
            destination.state = 0;
        } else {
            destination.state = originals[origin].state;
        }
    }
}

#endif
