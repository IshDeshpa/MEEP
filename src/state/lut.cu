#include "lut.hpp"
#include "state.hpp"
#include "extra/check.hpp"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <cuda_runtime.h>
#include <fstream>
#include <filesystem>
#include <array>

// Face: material IDs in tl, tr, bl, br order.
LUT::LUT(const char* f) : d_lut(nullptr), d_age_lut(nullptr), symmetry(false), age(false) {
    std::filesystem::path path(f);

    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("LUT file does not exist: " + path.string());
    }

    #if MEEP_FEATURE_PROBABILITY
    {
        // Matches Python's <4sBBBBI4B header.
        constexpr std::uint32_t entries =
            MEEP_FEATURE_SYMMETRY
                ? SYMMETRY_LUT_ELEMS
                : FACE_LUT_ELEMS;

        constexpr unsigned flags =
            (MEEP_FEATURE_AGE ? 1u : 0u) |
            (MEEP_FEATURE_SYMMETRY ? 2u : 0u);

        const std::array<unsigned char, PROBABILITY_HEADER_BYTES>
            expected_header = {
                'M', 'P', 'R', 'B',
                1,                              // Version.
                static_cast<unsigned char>(flags),
                sizeof(ProbabilityLUTEntry),    // Entry bytes.
                PROBABILITY_SCALE,
                static_cast<unsigned char>(entries),
                static_cast<unsigned char>(entries >> 8),
                static_cast<unsigned char>(entries >> 16),
                static_cast<unsigned char>(entries >> 24),
                1, 4, 16, 32                   // Thresholds out of 64.
            };

        constexpr std::size_t payload_bytes =
            entries * sizeof(ProbabilityLUTEntry);

        constexpr std::size_t expected_bytes =
            PROBABILITY_HEADER_BYTES + payload_bytes;

        if (std::filesystem::file_size(path) != expected_bytes) {
            throw std::runtime_error(
                "Probability LUT has incorrect size: " +
                path.string());
        }

        std::ifstream probability_file(path, std::ios::binary);

        if (!probability_file) {
            throw std::runtime_error(
                "Failed to open probability LUT: " +
                path.string());
        }

        std::array<unsigned char, PROBABILITY_HEADER_BYTES>
            header{};

        if (!probability_file.read(
                reinterpret_cast<char*>(header.data()),
                static_cast<std::streamsize>(header.size()))) {
            throw std::runtime_error(
                "Failed to read probability LUT header: " +
                path.string());
        }

        if (header != expected_header) {
            throw std::runtime_error(
                "Probability LUT header does not match "
                "this build's age/symmetry settings or format: " +
                path.string());
        }

        // Python exports little-endian entries.
        std::vector<unsigned char> payload(payload_bytes);

        if (!probability_file.read(
                reinterpret_cast<char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()))) {
            throw std::runtime_error(
                "Failed to read probability LUT entries: " +
                path.string());
        }

        std::vector<ProbabilityLUTEntry> host_entries(entries);

        for (std::uint32_t i = 0; i < entries; ++i) {
            ProbabilityLUTEntry entry = 0;

            for (unsigned byte = 0;
                 byte < sizeof(ProbabilityLUTEntry); ++byte) {
                entry |= ProbabilityLUTEntry{
                    payload[i * sizeof(ProbabilityLUTEntry) + byte]
                } << (8 * byte);
            }

            host_entries[i] = entry;
        }

        age = MEEP_FEATURE_AGE != 0;
        symmetry = MEEP_FEATURE_SYMMETRY != 0;

        try {
            CUDA_CHECK(cudaMalloc(
                &d_probability_lut, payload_bytes));

            CUDA_CHECK(cudaMemcpy(
                d_probability_lut,
                host_entries.data(),
                payload_bytes,
                cudaMemcpyHostToDevice));
        } catch (...) {
            if (d_probability_lut)
                cudaFree(d_probability_lut);

            d_probability_lut = nullptr;
            throw;
        }

        // Probability builds finish here.
        // Other builds use the existing deterministic loader below.
        return;
    }
    #endif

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

    #if MEEP_FEATURE_PROBABILITY
    if (d_probability_lut) cudaFree(d_probability_lut);
    #endif

}

DeviceLUTView LUT::deviceView() const {
    DeviceLUTView view{};

    view.lut = d_lut;
    view.symmetry = symmetry;
    view.age_lut = d_age_lut;
    view.age = age;

#if MEEP_FEATURE_PROBABILITY
    view.probability_lut = d_probability_lut;
#endif

    return view;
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

        // Reflect origin positions too; the reset code is unchanged.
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

#if MEEP_FEATURE_PROBABILITY

MEEP_HOST_DEVICE
AgeLUTEntry DeviceLUTView::lookupProbability(
    FaceETile index,
    unsigned roll) {

    unsigned table_index = index;

#if MEEP_FEATURE_SYMMETRY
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
        const unsigned temporary = left;
        left = right;
        right = temporary;
    }

    table_index = right * (right + 1) / 2 + left;
#endif

    const ProbabilityLUTEntry entry =
        probability_lut[table_index];

    constexpr unsigned code_shift =
        2 * PROBABILITY_OUTCOME_BITS;

    const unsigned code = static_cast<unsigned>(
        (entry >> code_shift) &
        ((1u << PROBABILITY_BITS) - 1u));

    // Threshold bytes: 1, 4, 16, 32 out of 64.
    constexpr std::uint32_t thresholds = 0x20100401u;

    const unsigned threshold =
        (thresholds >> (8 * code)) & 0xFFu;

    // Below threshold selects A; otherwise selects B.
    const bool choose_b =
        (roll & (PROBABILITY_SCALE - 1u)) >= threshold;

    const unsigned outcome_shift =
        choose_b ? PROBABILITY_OUTCOME_BITS : 0;

    AgeLUTEntry output = static_cast<AgeLUTEntry>(
        (entry >> outcome_shift) & PROBABILITY_OUTCOME_MASK);

#if MEEP_FEATURE_SYMMETRY
    if (was_mirrored) {
        const FaceETile elements =
            static_cast<FaceETile>(output);

        const FaceETile mirrored_elements =
            static_cast<FaceETile>(
                ((elements & cell0) >> ELEMENT_ID_BITS) |
                ((elements & cell1) << ELEMENT_ID_BITS) |
                ((elements & cell2) >> ELEMENT_ID_BITS) |
                ((elements & cell3) << ELEMENT_ID_BITS)
            );

#if MEEP_FEATURE_AGE
        const AgeLUTEntry origins = output >> FACE_ELEMENT_BITS;
        AgeLUTEntry mirrored_origins = 0;

        for (unsigned position = 0;
             position < CELLS_PER_FACE; ++position) {

            const unsigned mirrored_position = position ^ 1u;

            unsigned origin =
                (origins >> (mirrored_position * ORIGIN_BITS))
                & ORIGIN_MASK;

            // Reflect the input source as well as output position.
            if (origin < CELLS_PER_FACE)
                origin ^= 1u;

            mirrored_origins |=
                AgeLUTEntry{origin} << (position * ORIGIN_BITS);
        }

        output = AgeLUTEntry{mirrored_elements}
               | (mirrored_origins << FACE_ELEMENT_BITS);
#else
        output = mirrored_elements;
#endif
    }
#endif

    return output;
}

#endif // MEEP_FEATURE_PROBABILITY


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

// Cell lifecycles: the single source, edit freely (lifetime 1-15, rebuild).
// Unlisted elements never change; AIR must not get a lifecycle.
// ALWAYS_TRANSITION preserves deterministic transitions.

inline constexpr std::uint8_t ALWAYS_TRANSITION = 4;
struct LifecycleRule {
    std::uint8_t element, next, lifetime, probability;
};
constexpr LifecycleRule LIFECYCLE_RULES[] = {
    {3 /* LAVA */,      2 /* EARTH */, 15, 0},
    {5 /* STEAM */,     1 /* WATER */,  8, 1},
    {6 /* FIRE */,      9 /* HOTAIR */, 4, 2},
    {8 /* ICE */,       1 /* WATER */, 15, 1},
    {9 /* HOTAIR */,    0 /* AIR */,    8, 1},
    {10 /* EXPLOSION */, 6 /* FIRE */,  2, 1}, // Faster beat: EXPLOSION_TICK_PERIOD.
};

// Entry byte: lifetime << 4 | next.
static constexpr std::uint8_t lifecycleByte(unsigned element) {
    for (const LifecycleRule& rule : LIFECYCLE_RULES)
        if (rule.element == element)
            return static_cast<std::uint8_t>((rule.lifetime << ELEMENT_ID_BITS) | rule.next);
    return static_cast<std::uint8_t>(element); // Lifetime 0: stays itself.
}

static constexpr std::uint64_t packLifecycleWord(unsigned first_element) {
    std::uint64_t word = 0;
    for (unsigned i = 0; i < 8; ++i)
        word |= std::uint64_t{lifecycleByte(first_element + i)} << (8 * i);
    return word;
}

// Table folded into two constants: lookups are shifts, no memory access.
constexpr std::uint64_t LIFECYCLE_LO = packLifecycleWord(0); // Elements 0-7.
constexpr std::uint64_t LIFECYCLE_HI = packLifecycleWord(8); // Elements 8-15.

MEEP_HOST_DEVICE std::uint8_t lifecycleEntry(unsigned element) {
    return static_cast<std::uint8_t>(
        ((element < 8 ? LIFECYCLE_LO : LIFECYCLE_HI) >> (8 * (element & 7u))) & 0xffu);
}
MEEP_HOST_DEVICE unsigned lifecycleLifetime(unsigned element) {
    return lifecycleEntry(element) >> ELEMENT_ID_BITS;
}
MEEP_HOST_DEVICE unsigned lifecycleNext(unsigned element) {
    return lifecycleEntry(element) & (LUT_ELEMENT_COUNT - 1);
}

#if MEEP_FEATURE_PROBABILITY
static constexpr std::uint64_t packLifecycleProbabilities() {
    std::uint64_t packed = 0;

    for (unsigned element = 0; element < LUT_ELEMENT_COUNT; ++element) {
        unsigned code = ALWAYS_TRANSITION;

        for (const LifecycleRule& rule : LIFECYCLE_RULES) {
            if (rule.element == element) {
                code = rule.probability;
                break;
            }
        }

        packed |= std::uint64_t{code} << (3 * element);
    }

    return packed;
}

constexpr std::uint64_t LIFECYCLE_PROBABILITIES =
    packLifecycleProbabilities();

MEEP_HOST_DEVICE
unsigned lifecycleProbability(unsigned element) {
    return static_cast<unsigned>(
        (LIFECYCLE_PROBABILITIES >> (3 * element)) & 7u);
}
#endif

// Two __byte_perm (PRMT) lookups cover elements 0-7 and 8-15; element bit 3
// picks per byte.
__device__ std::uint32_t lifecycleEntries4(std::uint32_t elements) {
    constexpr std::uint32_t table0 = static_cast<std::uint32_t>(LIFECYCLE_LO);       // 0-3
    constexpr std::uint32_t table1 = static_cast<std::uint32_t>(LIFECYCLE_LO >> 32); // 4-7
    constexpr std::uint32_t table2 = static_cast<std::uint32_t>(LIFECYCLE_HI);       // 8-11
    constexpr std::uint32_t table3 = static_cast<std::uint32_t>(LIFECYCLE_HI >> 32); // 12-15
    // Selector nibble i = low 3 bits of byte i's element.
    const std::uint32_t low3 = elements & 0x07070707u;
    const std::uint32_t spread = low3 | (low3 >> 4);
    const std::uint32_t selector = (spread & 0xFFu) | ((spread >> 8) & 0xFF00u);
    const std::uint32_t from_low = __byte_perm(table0, table1, selector);
    const std::uint32_t from_high = __byte_perm(table2, table3, selector);
    const std::uint32_t use_high = ((elements >> 3) & 0x01010101u) * 0xFFu;
    return (from_low & ~use_high) | (from_high & use_high);
}

static constexpr bool lifecycleRulesValid() {
    for (const LifecycleRule& rule : LIFECYCLE_RULES)
        if (rule.element >= LUT_ELEMENT_COUNT || rule.next >= LUT_ELEMENT_COUNT ||
            rule.lifetime < 1 || rule.lifetime > MAX_CELL_AGE || rule.probability > ALWAYS_TRANSITION) 
            return false;
    return true;
}
static_assert(lifecycleRulesValid(), "Lifecycle element or lifetime out of range");
static_assert(lifecycleByte(0) == 0u, "AIR never changes");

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

    // Snapshot input ages first; ternaries, not a runtime-indexed array,
    // keep them out of local memory.
    const unsigned age_tl = input.cells[tl].state;
    const unsigned age_tr = input.cells[tr].state;
    const unsigned age_bl = input.cells[bl].state;
    const unsigned age_br = input.cells[br].state;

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

        // Origins 0-3 = tl, tr, bl, br; RESET_ORIGIN_CODE = age 0.
        const unsigned age =
            origin == 0 ? age_tl :
            origin == 1 ? age_tr :
            origin == 2 ? age_bl :
            origin == 3 ? age_br : 0u;
        destination.state = static_cast<std::uint8_t>(age);
    }
}

#endif
