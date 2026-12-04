#ifndef NNC_TYPES_H_
#define NNC_TYPES_H_

#include <stddef.h>

#ifdef __cplusplus
extern "C"
{
#endif

/*____________________ macros _________________________*/
#ifndef FALSE
#define FALSE               (0x0u)
#endif

#ifndef TRUE
#define TRUE                (0x1u)
#endif

#ifndef NULL
#ifdef __cplusplus
#define NULL                (0)
#else
#define NULL                ((void *) 0)
#endif
#endif

#define U8_MAX              (255u)
#define U8_MIN              (0u)
#define S8_MAX              (127)
#define S8_MIN              (-128)
#define U16_MAX             (65535u)
#define U16_MIN             (0u)
#define S16_MAX             (32767)
#define S16_MIN             (-32768)
#define U32_MAX             (4294967295u)
#define U32_MIN             (0u)
#define S32_MAX             (2147483647)
#define S32_MIN             (-2147483648)

// 指针入口对齐断言, 使 NEON 侧始终发向量访存
#define NNC_ASSUME_ALIGNED16(p) ((__typeof__(p))__builtin_assume_aligned((p), 16))

/*____________________ struct _________________________*/
typedef unsigned char       bool_t;
typedef unsigned char       u8_t;
typedef signed char         s8_t;
typedef unsigned short      u16_t;
typedef signed short        s16_t;
typedef unsigned int        u32_t;
typedef signed int          s32_t;
typedef unsigned long long  u64_t;
typedef signed long long    s64_t;
typedef float               f32_t;
typedef double              f64_t;

#ifdef __cplusplus
}
#endif

#endif
