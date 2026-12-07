#ifndef TRK_TYPES_H
#define TRK_TYPES_H
#include <stdint.h>
#include <stddef.h>
typedef uint8_t u8_t; typedef int8_t s8_t;
typedef uint16_t u16_t; typedef int16_t s16_t;
typedef uint32_t u32_t; typedef int32_t s32_t;
// u64/s64 与 nn_com nnc_types.h 同拼写: uint64_t 在 LP64 下是 unsigned long, 与其 long long 冲突 (ABI 等价, 仅 64 位)
typedef unsigned long long u64_t; typedef long long s64_t;
typedef float f32_t; typedef double f64_t;
#ifndef TRUE
#define TRUE (1u)
#endif
#ifndef FALSE
#define FALSE (0u)
#endif
#define TRK_ALIGN64 __attribute__((aligned(64)))
#endif
