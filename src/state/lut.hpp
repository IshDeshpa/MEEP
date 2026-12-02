#pragma once

#include "extra/cuda_compat.hpp"
#include "config.hpp"

#include <cstddef>
#include <cstdint>

// Four material IDs: top-left, top-right, bottom-left, bottom-right.
using FaceETile = std::uint16_t;
using AgeLUTEntry = std::uint32_t;

#ifndef MEEP_FEATURE_AGE
#define MEEP_FEATURE_AGE 0
#endif

#ifndef MEEP_FEATURE_PROBABILITY
#define MEEP_FEATURE_PROBABILITY 0
#endif

#ifndef MEEP_FEATURE_SYMMETRY
#define MEEP_FEATURE_SYMMETRY 0
#endif

#if MEEP_FEATURE_PROBABILITY
#error "Probability support is not implemented yet"
#endif


#ifndef MEEP_SRC_DIR
#define MEEP_SRC_DIR "src"
#endif
inline constexpr char DEFAULT_LUT_PATH[] =
    MEEP_SRC_DIR "/build/lut.bin";

inline constexpr unsigned ELEMENT_ID_BITS = 4;

inline constexpr std::size_t LUT_ELEMENT_COUNT =
    std::size_t{1} << ELEMENT_ID_BITS;

inline constexpr std::size_t COLUMN_COUNT =
    LUT_ELEMENT_COUNT * LUT_ELEMENT_COUNT;

// Naive full table.
inline constexpr std::size_t FACE_LUT_ELEMS =
    COLUMN_COUNT * COLUMN_COUNT;

inline constexpr std::size_t FACE_LUT_SIZE =
    FACE_LUT_ELEMS * sizeof(FaceETile);

// Symmetry-compressed table.
inline constexpr std::size_t SYMMETRY_LUT_ELEMS =
    COLUMN_COUNT * (COLUMN_COUNT + 1) / 2;

inline constexpr std::size_t SYMMETRY_LUT_SIZE =
    SYMMETRY_LUT_ELEMS * sizeof(FaceETile);

inline constexpr unsigned CELLS_PER_FACE = 4;

inline constexpr unsigned FACE_ELEMENT_BITS =
    CELLS_PER_FACE * ELEMENT_ID_BITS;

inline constexpr unsigned RESET_ORIGIN_CODE = CELLS_PER_FACE;
inline constexpr unsigned ORIGIN_BITS = 3;
inline constexpr unsigned ORIGIN_MASK =
    (1u << ORIGIN_BITS) - 1u;

inline constexpr std::size_t AGE_FACE_LUT_SIZE =
    FACE_LUT_ELEMS * sizeof(AgeLUTEntry);

inline constexpr std::size_t AGE_SYMMETRY_LUT_SIZE =
    SYMMETRY_LUT_ELEMS * sizeof(AgeLUTEntry);

#if MEEP_FEATURE_AGE
// Cell::state holds the cell's age, saturating at MAX_CELL_AGE.
inline constexpr unsigned CELL_AGE_BITS = 4;
inline constexpr unsigned MAX_CELL_AGE = (1u << CELL_AGE_BITS) - 1u;

// Lifecycles (table in lut.cu): once a cell's age reaches its element's
// lifetime (1..MAX_CELL_AGE), it becomes the next element with age 0. Lifetime
// 0 means the element never changes. lifecycleEntry returns the same byte as
// lut_gen.py's .lifecycle.bin: lifetime << 4 | next.
MEEP_HOST_DEVICE std::uint8_t lifecycleEntry(unsigned element);
MEEP_HOST_DEVICE unsigned lifecycleLifetime(unsigned element);
MEEP_HOST_DEVICE unsigned lifecycleNext(unsigned element);
// Four cells at once: byte i of the result is lifecycleEntry() of the element
// in the low nibble of byte i of `elements` (high nibbles must be zero).
MEEP_DEVICE std::uint32_t lifecycleEntries4(std::uint32_t elements);
#endif

constexpr FaceETile cell0 = 0xF000;
constexpr FaceETile cell1 = 0x0F00;
constexpr FaceETile cell2 = 0x00F0;
constexpr FaceETile cell3 = 0x000F;

struct CubeTile;
struct DeviceLUTView;

struct LUT {
    FaceETile* d_lut = nullptr;
    AgeLUTEntry* d_age_lut = nullptr;

    bool symmetry = false;
    bool age = false;

    LUT(const char* f);
    ~LUT();
    LUT(const LUT&) = delete;
    LUT& operator=(const LUT&) = delete;

    DeviceLUTView deviceView() const;
};

struct DeviceLUTView {
    const FaceETile* lut = nullptr;
    bool symmetry = false;

    const AgeLUTEntry* age_lut = nullptr;
    bool age = false;

    // Existing no-age lookup.
    MEEP_HOST_DEVICE FaceETile lookup(FaceETile index);

    // New lookup returning elements plus age-origin metadata.
    MEEP_HOST_DEVICE AgeLUTEntry lookupAge(FaceETile index);
};

static_assert(sizeof(FaceETile) == 2);
static_assert(sizeof(AgeLUTEntry) == 4);

static_assert(
    FACE_ELEMENT_BITS + CELLS_PER_FACE * ORIGIN_BITS
    <= sizeof(AgeLUTEntry) * 8
);

MEEP_HOST_DEVICE
FaceETile packFace(const CubeTile& tile, unsigned tl, unsigned tr, unsigned bl, unsigned br);

// Replace only material IDs; reserved state bits remain unchanged.
MEEP_HOST_DEVICE
void unpackFace(FaceETile face, CubeTile& tile, unsigned tl, unsigned tr, unsigned bl, unsigned br);

MEEP_HOST_DEVICE
void unpackAgeFace(AgeLUTEntry entry, const CubeTile& input, CubeTile& output, unsigned tl, unsigned tr, unsigned bl, unsigned br);