//! An UTF-8 validation implemented using a DFA.
//! However rather than interpreting the DFA conventionally, the input is converted to
//! State->State transitions which can then be reduced associatively.

use core::{arch::x86_64::*, fmt::Debug, mem::transmute};
use std::{
    array::{self},
    ops::{Add, AddAssign},
};

use crate::shift_dfa::{ByteClass, CLASS_LUT, ForwardDfa, ROR_CLASS_LUT, dfa_ror_offset};

static C_LUT: [u8; 128] = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 7, 7, 9, 10, 10, 10, 11, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 12,
];

/// Full transition LUT
pub static T_LUT: [u64; 16] = [
    0x06_06_06_06_06_06_00,
    0x06_06_06_04_04_02_01,
    0x06_06_06_05_05_02_01,
    0x06_06_06_05_05_03_01,
    0x06_06_06_06_06_06_06,
    0x06_06_06_06_06_00_06,
    0x06_06_06_00_06_06_06,
    0x06_06_06_00_00_06_06,
    0x06_06_06_06_00_06_06,
    0x06_00_06_06_06_06_06,
    0x06_00_00_06_06_06_06,
    0x06_06_00_06_06_06_06,
    0x06_06_06_06_06_06_06,
    0x00_00_00_00_00_00_00,
    0x00_00_00_00_00_00_00,
    0x00_00_00_00_00_00_00,
];

/// # Safety
/// Lul no :kekwyou:
#[unsafe(no_mangle)]
pub fn check_utf8_avx(data: &[u8]) -> bool {
    unsafe {
        let c_lut1 = _mm512_loadu_epi8(&C_LUT[0] as *const u8 as *const i8);
        let c_lut2 = _mm512_loadu_epi8(&C_LUT[64] as *const u8 as *const i8);
        let t_lut1 = _mm512_loadu_epi64(&T_LUT[0] as *const u64 as *const i64);
        let t_lut2 = _mm512_loadu_epi64(&T_LUT[8] as *const u64 as *const i64);
        let s_lut1 = _mm512_slli_epi64(t_lut1, 3);
        let s_lut2 = _mm512_slli_epi64(t_lut2, 3);
        let _shuffle_offset = _mm512_maskz_set1_epi32(_cvtu32_mask16(0xcccc), 0x08080808);

        #[rustfmt::skip]
        let process_chunk = |chunk: &[u8; 64]| {
            let chunk = _mm512_loadu_epi8(chunk.as_ptr() as *const i8);
            let mask = _mm512_movepi8_mask(chunk);
            // if mask == 0 {
            //     _mm512_set1_epi64(T_LUT[0] as i64)
            // } else {
                // let classes = _mm512_maskz_permutex2var_epi8(mask, c_lut1, chunk, c_lut2);
                // let transitions_0 = _mm512_permutex2var_epi64(t_lut1, classes, t_lut2);
                // let transitions_1 = _mm512_permutex2var_epi64(t_lut1, _mm512_srli_epi64(classes, 8), t_lut2);
                // let transitions_2 = _mm512_permutex2var_epi64(t_lut1, _mm512_srli_epi64(classes, 16), t_lut2);
                // let transitions_3 = _mm512_permutex2var_epi64(t_lut1, _mm512_srli_epi64(classes, 24), t_lut2);
                // let transitions_4 = _mm512_permutex2var_epi64(t_lut1, _mm512_srli_epi64(classes, 32), t_lut2);
                // let transitions_5 = _mm512_permutex2var_epi64(t_lut1, _mm512_srli_epi64(classes, 40), t_lut2);
                // let transitions_6 = _mm512_permutex2var_epi64(t_lut1, _mm512_srli_epi64(classes, 48), t_lut2);
                // let transitions_7 = _mm512_permutex2var_epi64(t_lut1, _mm512_srli_epi64(classes, 56), t_lut2);
                // let transitions_01 = _mm512_shuffle_epi8(transitions_0, _mm512_or_epi64(transitions_1, shuffle_offset));
                // let transitions_23 = _mm512_shuffle_epi8(transitions_2, _mm512_or_epi64(transitions_3, shuffle_offset));
                // let transitions_45 = _mm512_shuffle_epi8(transitions_4, _mm512_or_epi64(transitions_5, shuffle_offset));
                // let transitions_67 = _mm512_shuffle_epi8(transitions_6, _mm512_or_epi64(transitions_7, shuffle_offset));
                // let transitions_0123 = _mm512_shuffle_epi8(transitions_01, _mm512_or_epi64(transitions_23, shuffle_offset));
                // let transitions_4567 = _mm512_shuffle_epi8(transitions_45, _mm512_or_epi64(transitions_67, shuffle_offset));
                // _mm512_shuffle_epi8(transitions_0123, _mm512_or_epi64(transitions_4567, shuffle_offset))
                let classes = _mm512_maskz_permutex2var_epi8(mask, c_lut1, chunk, c_lut2);
                let transitions_0 = _mm512_permutex2var_epi64(s_lut1, classes, s_lut2);
                let transitions_1 = _mm512_permutex2var_epi64(s_lut1, _mm512_srli_epi64(classes, 8), s_lut2);
                let transitions_2 = _mm512_permutex2var_epi64(s_lut1, _mm512_srli_epi64(classes, 16), s_lut2);
                let transitions_3 = _mm512_permutex2var_epi64(s_lut1, _mm512_srli_epi64(classes, 24), s_lut2);
                let transitions_4 = _mm512_permutex2var_epi64(s_lut1, _mm512_srli_epi64(classes, 32), s_lut2);
                let transitions_5 = _mm512_permutex2var_epi64(s_lut1, _mm512_srli_epi64(classes, 40), s_lut2);
                let transitions_6 = _mm512_permutex2var_epi64(s_lut1, _mm512_srli_epi64(classes, 48), s_lut2);
                let transitions_7 = _mm512_permutex2var_epi64(s_lut1, _mm512_srli_epi64(classes, 56), s_lut2);
                let transitions_01 = _mm512_multishift_epi64_epi8(transitions_1, transitions_0);
                let transitions_23 = _mm512_multishift_epi64_epi8(transitions_3, transitions_2);
                let transitions_45 = _mm512_multishift_epi64_epi8(transitions_5, transitions_4);
                let transitions_67 = _mm512_multishift_epi64_epi8(transitions_7, transitions_6);
                let transitions_0123 = _mm512_multishift_epi64_epi8(transitions_23, transitions_01);
                let transitions_4567 = _mm512_multishift_epi64_epi8(transitions_67, transitions_45);
                let transitions_01234567 =_mm512_multishift_epi64_epi8(transitions_4567, transitions_0123);
                _mm512_srli_epi64(transitions_01234567, 3)
            // }
        };

        // NOTE: Merging can be done using 2 shuffles to perform a horizontal reduction in each
        // vector separately and then a permute to join them together. This should result in lower
        // latency on most CPUs, but likely worse throughput.
        let merge_shuffle = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
        let merge_mask = _mm512_set_epi64(
            0x7070707070707070u64 as i64,
            0x6060606060606060u64 as i64,
            0x5050505050505050u64 as i64,
            0x4040404040404040u64 as i64,
            0x3030303030303030u64 as i64,
            0x2020202020202020u64 as i64,
            0x1010101010101010u64 as i64,
            0x0000000000000000u64 as i64,
        );
        let merge_adjecent = |a: __m512i, b: __m512i| {
            let idx = _mm512_permutex2var_epi64(a, merge_shuffle, b);
            let idx = _mm512_or_epi64(idx, merge_mask);
            _mm512_permutex2var_epi8(a, idx, b)
        };

        // let merge_adjecent = |a: __m512i, b: __m512i| {
        //     let a = _mm512_shuffle_epi8(a, a);
        //     let b = _mm512_shuffle_epi8(b, b);
        //     _mm512_permutex2var_epi64(a, merge_shuffle, b)
        // };

        let (bulk, remainder) = data.as_chunks::<64>();
        let transition = bulk
            .iter()
            .map(process_chunk)
            .fold(_mm512_set1_epi64(0x0706050403020100), |a, b| {
                merge_adjecent(a, b)
            });
        remainder
            .iter()
            .rev()
            .map(|c| {
                *T_LUT.get_unchecked(if *c < 128 {
                    0
                } else {
                    C_LUT[(*c - 128) as usize]
                } as usize)
            })
            .chain(
                transmute::<__m512i, [u64; 8]>(transition)
                    .iter()
                    .copied()
                    .rev(),
            )
            .fold(0, |acc, s| s.to_le_bytes()[acc as usize])
            == 0
    }
}

#[expect(non_camel_case_types, unused)]
#[repr(transparent)]
#[derive(Clone, Copy)]
struct i32x16(__m512i);
impl i32x16 {
    fn gather<const N: i32>(self, base: *const i32) -> Self {
        unsafe { Self(_mm512_i32gather_epi32::<N>(self.0, base)) }
    }
}
impl Add for i32x16 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        unsafe { Self(_mm512_add_epi32(self.0, rhs.0)) }
    }
}
impl Add<i32> for i32x16 {
    type Output = Self;
    fn add(self, rhs: i32) -> Self::Output {
        unsafe { Self(_mm512_add_epi32(self.0, _mm512_set1_epi32(rhs))) }
    }
}
impl AddAssign for i32x16 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl AddAssign<i32> for i32x16 {
    fn add_assign(&mut self, rhs: i32) {
        *self = *self + rhs
    }
}
impl Debug for i32x16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut tmp = [0i32; 16];
        unsafe {
            _mm512_storeu_epi32(tmp.as_mut_ptr(), self.0);
        }
        tmp.fmt(f)
    }
}
impl From<__m512i> for i32x16 {
    fn from(value: __m512i) -> Self {
        Self(value)
    }
}

/// 16 Parallel shift automata
#[unsafe(no_mangle)]
pub fn parallel_automata(data: &[u8]) -> bool {
    let mut state;
    let rest;
    if data.len() < 68 {
        state = dfa_ror_offset(ForwardDfa::Ok);
        rest = data;
    } else {
        if let Some(byte) = data.first() {
            if byte >> 6 == 2 {
                // an UTF8 string cannot start with a continuation byte
                return false;
            }
        } else {
            // Empty string is valid string
            return true;
        }

        let mut bulk_len = (data.len() & 0xffffffffffffffc0) + 4;
        if bulk_len > data.len() {
            bulk_len -= 64;
        }
        rest = &data[bulk_len..];
        state = unsafe {
            // TODO: the byte classes should be arranged to make testing sync byte trivial
            let c_lut1 = _mm512_loadu_epi8(&CLASS_LUT[128] as *const u8 as *const i8);
            let c_lut2 = _mm512_loadu_epi8(&CLASS_LUT[192] as *const u8 as *const i8);
            let t_lut = _mm512_loadu_epi32(ROR_CLASS_LUT.as_ptr() as *const i32);
            let mut states = _mm512_set1_epi32(dfa_ror_offset(ForwardDfa::Ok) as i32);

            let chunk_size = bulk_len >> 6;
            let mut i = 0;

            let mut words1;
            let mut words2;
            {
                let tmp1: [i64; 8] = array::from_fn(|j| {
                    ((data.as_ptr() as *const i32).add(2 * (7 - j) * chunk_size + i) as *const i64)
                        .read_unaligned()
                });
                let tmp2: [i64; 8] = array::from_fn(|j| {
                    ((data.as_ptr() as *const i32).add((2 * (7 - j) + 1) * chunk_size + i)
                        as *const i64)
                        .read_unaligned()
                });
                let tmp1 = _mm512_load_epi64(tmp1.as_ptr());
                let tmp2 = _mm512_load_epi64(tmp2.as_ptr());
                i += 2;

                words1 = _mm512_mask_shuffle_epi32::<0xa0>(tmp2, 0xaaaa, tmp1);
                words2 = _mm512_mask_shuffle_epi32::<0xf5>(tmp1, 0x5555, tmp2);
            };

            let ascii = _mm512_movepi8_mask(words1);
            let classes = _mm512_maskz_permutex2var_epi8(ascii, c_lut1, words1, c_lut2);
            let sync_bytes =
                _mm512_cmple_epi8_mask(classes, _mm512_set1_epi8(ByteClass::Four3 as i8));
            let sb0 = _pext_u64(sync_bytes, 0x1111111111111111);
            let sb1 = _pext_u64(sync_bytes, 0x2222222222222222) | sb0;
            let sb2 = _pext_u64(sync_bytes, 0x4444444444444444) | sb1;
            let sb3 = _pext_u64(sync_bytes, 0x8888888888888888) | sb2;
            let transitions = _mm512_permutexvar_epi32(classes, t_lut);
            states = _mm512_mask_rorv_epi32(states, sb0 as u16, transitions, states);
            let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 8), t_lut);
            states = _mm512_mask_rorv_epi32(states, sb1 as u16, transitions, states);
            let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 16), t_lut);
            states = _mm512_mask_rorv_epi32(states, sb2 as u16, transitions, states);
            let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 24), t_lut);
            states = _mm512_mask_rorv_epi32(states, sb3 as u16, transitions, states);

            for _ in 1..(chunk_size + 1) / 2 {
                let ascii = _mm512_movepi8_mask(words2);
                let classes = _mm512_maskz_permutex2var_epi8(ascii, c_lut1, words2, c_lut2);
                let transitions = _mm512_permutexvar_epi32(classes, t_lut);
                states = _mm512_rorv_epi32(transitions, states);
                let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 8), t_lut);
                states = _mm512_rorv_epi32(transitions, states);
                let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 16), t_lut);
                states = _mm512_rorv_epi32(transitions, states);
                let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 24), t_lut);
                states = _mm512_rorv_epi32(transitions, states);

                {
                    let tmp1: [i64; 8] = array::from_fn(|j| {
                        ((data.as_ptr() as *const i32).add(2 * (7 - j) * chunk_size + i)
                            as *const i64)
                            .read_unaligned()
                    });
                    let tmp2: [i64; 8] = array::from_fn(|j| {
                        ((data.as_ptr() as *const i32).add((2 * (7 - j) + 1) * chunk_size + i)
                            as *const i64)
                            .read_unaligned()
                    });
                    let tmp1 = _mm512_load_epi64(tmp1.as_ptr());
                    let tmp2 = _mm512_load_epi64(tmp2.as_ptr());
                    i += 2;

                    words1 = _mm512_mask_shuffle_epi32::<0xa0>(tmp2, 0xaaaa, tmp1);
                    words2 = _mm512_mask_shuffle_epi32::<0xf5>(tmp1, 0x5555, tmp2);
                };

                let ascii = _mm512_movepi8_mask(words1);
                let classes = _mm512_maskz_permutex2var_epi8(ascii, c_lut1, words1, c_lut2);
                let transitions = _mm512_permutexvar_epi32(classes, t_lut);
                states = _mm512_rorv_epi32(transitions, states);
                let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 8), t_lut);
                states = _mm512_rorv_epi32(transitions, states);
                let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 16), t_lut);
                states = _mm512_rorv_epi32(transitions, states);
                let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 24), t_lut);
                states = _mm512_rorv_epi32(transitions, states);
            }
            if chunk_size % 2 == 0 && chunk_size > 0 {
                let ascii = _mm512_movepi8_mask(words2);
                let classes = _mm512_maskz_permutex2var_epi8(ascii, c_lut1, words2, c_lut2);
                let transitions = _mm512_permutexvar_epi32(classes, t_lut);
                states = _mm512_rorv_epi32(transitions, states);
                let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 8), t_lut);
                states = _mm512_rorv_epi32(transitions, states);
                let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 16), t_lut);
                states = _mm512_rorv_epi32(transitions, states);
                let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 24), t_lut);
                states = _mm512_rorv_epi32(transitions, states);

                words2 = {
                    let tmp: [i32; 16] = array::from_fn(|j| {
                        (data.as_ptr() as *const i32)
                            .add((15 - j) * chunk_size + i)
                            .read_unaligned()
                    });
                    _mm512_load_epi32(tmp.as_ptr())
                };
            }

            let ascii = _mm512_movepi8_mask(words2);
            let classes = _mm512_maskz_permutex2var_epi8(ascii, c_lut1, words2, c_lut2);
            let transitions = _mm512_permutexvar_epi32(classes, t_lut);
            states = _mm512_mask_rorv_epi32(states, !(sb0 << 1) as u16, transitions, states);
            let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 8), t_lut);
            states = _mm512_mask_rorv_epi32(states, !(sb1 << 1) as u16, transitions, states);
            let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 16), t_lut);
            states = _mm512_mask_rorv_epi32(states, !(sb2 << 1) as u16, transitions, states);
            let transitions = _mm512_permutevar_epi32(_mm512_srli_epi32(classes, 24), t_lut);
            states = _mm512_mask_rorv_epi32(states, !(sb3 << 1) as u16, transitions, states);

            let accepting = _mm512_cmpeq_epi32_mask(
                _mm512_and_epi32(states, _mm512_set1_epi32(0x1f)),
                _mm512_set1_epi32(dfa_ror_offset(ForwardDfa::Ok) as i32),
            );
            if accepting != 0xffff && accepting != 0xfffe {
                return false;
            }
            _mm_extract_epi32::<0>(_mm512_castsi512_si128(states)) as u32 // extract the state of the last automaton, this is the one we should run until end of string.
        }
    }

    for byte in rest {
        state = ROR_CLASS_LUT[CLASS_LUT[*byte as usize] as usize].rotate_right(state);
    }
    (state & 0x1f) == dfa_ror_offset(ForwardDfa::Ok)
}

// pub fn parallel_automata_v2(data: &[u8]) -> bool {
//     let mut chunk_len = (data.len() + 60) / 128;
//     if chunk_len > 0 {
//         unsafe {
//             let mut states = _mm512_set1_epi32(11);
//             states = _mm512_mask_set1_epi32(states, 1, 6);
//         }
//     }
// }

// unsafe fn strided_iter(data: &[u8]) -> impl Iterator<Item = __m512i> + use<'_> {
//     let chongus_size = (data.len() + 60) / 1024;
//     (0..chongus_size)
//         .map(move |i| {
//             transpose_i32x16(array::from_fn::<_, 16, _>(|j| {
//                 _mm512_loadu_epi8(
//                     (data.as_ptr() as *const i8)
//                         .wrapping_add(64 * i)
//                         .wrapping_add(j * chongus_size),
//                 )
//             }))
//         })
//         .flatten()
// }

// sat
// offsets: [6, 16, 19, 1, 25, 24, 18, 30, 0, 11]
// transitions:
// [0, 8, 8, 8, 8, 8, 8, 8, 8, 0] 00000000000000000011000110000000 0x3180
// [8, 0, 8, 1, 1, 8, 3, 3, 8, 9] 00000000000000001000010000000000 0x8400
// [8, 0, 8, 1, 1, 3, 3, 8, 8, 9] 00000000000000001001110011000000 0x9cc0
// [8, 0, 1, 1, 8, 3, 3, 8, 8, 9] 00000000000000000000100001000000 0x840
// [1, 8, 8, 8, 8, 8, 8, 8, 8, 1] 00000000000000001100111001000000 0xce40
// [2, 8, 8, 8, 8, 8, 8, 8, 8, 2] 00000000000000001100011000000000 0xc600
// [3, 8, 8, 8, 8, 8, 8, 8, 8, 3] 00000000000000001001010010000000 0x9480
// [4, 8, 8, 8, 8, 8, 8, 8, 8, 4] 00000000000000001111011110000000 0xf780
// [5, 8, 8, 8, 8, 8, 8, 8, 8, 5] 00000001100001100101100000100000 0x1865820
// [6, 8, 8, 8, 8, 8, 8, 8, 8, 6] 00100001000001100101100000100000 0x21065820
// [7, 8, 8, 8, 8, 8, 8, 8, 8, 7] 01100000000001100101100000100000 0x60065820
// [8, 8, 8, 8, 8, 8, 8, 8, 8, 8] 00000000000000000000000000000000 0x0

fn transpose_i32x16(mut mat: [__m512i; 16]) -> [__m512i; 16] {
    #[inline]
    fn swap_smol(a: &mut __m512i, b: &mut __m512i, c: &mut __m512i, d: &mut __m512i) {
        unsafe {
            let tmp = _mm512_unpacklo_epi32(*a, *b);
            *b = _mm512_unpackhi_epi32(*a, *b);
            *a = tmp;
            let tmp = _mm512_unpacklo_epi32(*c, *d);
            *d = _mm512_unpackhi_epi32(*c, *d);
            *c = tmp;
            let tmp = _mm512_unpackhi_epi64(*a, *c);
            *a = _mm512_unpacklo_epi64(*a, *c);
            *c = _mm512_unpacklo_epi64(*b, *d);
            *d = _mm512_unpackhi_epi64(*b, *d);
            *b = tmp;
        }
    }

    #[inline]
    fn swap_big(a: &mut __m512i, b: &mut __m512i, c: &mut __m512i, d: &mut __m512i) {
        unsafe {
            let tmp = _mm512_shuffle_i32x4::<0x88>(*a, *b);
            *b = _mm512_shuffle_i32x4::<0xdd>(*a, *b);
            *a = tmp;
            let tmp = _mm512_shuffle_i32x4::<0x88>(*c, *d);
            *d = _mm512_shuffle_i32x4::<0xdd>(*c, *d);
            *c = tmp;

            let tmp = _mm512_shuffle_i32x4::<0x88>(*a, *c);
            *c = _mm512_shuffle_i32x4::<0xdd>(*a, *c);
            *a = tmp;
            let tmp = _mm512_shuffle_i32x4::<0x88>(*b, *d);
            *d = _mm512_shuffle_i32x4::<0xdd>(*b, *d);
            *b = tmp;
        }
    }

    let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = mat.each_mut();
    swap_smol(a, b, c, d);
    swap_smol(e, f, g, h);
    swap_smol(i, j, k, l);
    swap_smol(m, n, o, p);

    swap_big(a, e, i, m);
    swap_big(b, f, j, n);
    swap_big(c, g, k, o);
    swap_big(d, h, l, p);

    mat
}
fn transpose_i32x8(mut mat: [__m256i; 8]) -> [__m256i; 8] {
    #[inline]
    fn swap_smol(a: &mut __m256i, b: &mut __m256i, c: &mut __m256i, d: &mut __m256i) {
        unsafe {
            let tmp = _mm256_unpacklo_epi32(*a, *b);
            *b = _mm256_unpackhi_epi32(*a, *b);
            *a = tmp;
            let tmp = _mm256_unpacklo_epi32(*c, *d);
            *d = _mm256_unpackhi_epi32(*c, *d);
            *c = tmp;
            let tmp = _mm256_unpackhi_epi64(*a, *c);
            *a = _mm256_unpacklo_epi64(*a, *c);
            *c = _mm256_unpacklo_epi64(*b, *d);
            *d = _mm256_unpackhi_epi64(*b, *d);
            *b = tmp;
        }
    }

    #[inline]
    fn swap_big(a: &mut __m256i, b: &mut __m256i) {
        unsafe {
            let tmp = _mm256_permute2x128_si256::<0x20>(*a, *b);
            *b = _mm256_permute2x128_si256::<0x31>(*a, *b);
            *a = tmp;
        }
    }

    let [a, b, c, d, e, f, g, h] = mat.each_mut();
    swap_smol(a, b, c, d);
    swap_smol(e, f, g, h);

    swap_big(a, e);
    swap_big(b, f);
    swap_big(c, g);
    swap_big(d, h);

    mat
}

// TODO:
// [x] avx512 aligned
// [ ] avx512 unaligned
// [ ] avx512 gather32
// [ ] avx512 gather64 swap2
// [x] avx256 aligned
// [x] avx256 aligned doubled
// [ ] avx256 unaligned
// [ ] avx256 gather32
// [ ] avx256 gather64 swap2

pub fn validate_512_aligned(data: &[u8]) -> bool {
    let mut state = dfa_ror_offset(ForwardDfa::Ok);
    let (preamble, mut bulk) = data.split_at(data.len().min(data.as_ptr().align_offset(64)));
    for byte in preamble {
        state = ROR_CLASS_LUT[CLASS_LUT[*byte as usize] as usize].rotate_right(state);
    }
    if bulk.len() >= 1028 {
        let chunk_count = (bulk.len() - 4) / 1024;
        unsafe {
            let mut states = _mm512_set1_epi32(dfa_ror_offset(ForwardDfa::Sync) as i32);
            states = _mm512_mask_set1_epi32(states, 1, state as i32);
            for i in 0..chunk_count {
                let chunks = array::from_fn(|j| {
                    _mm512_load_si512(
                        bulk.as_ptr().wrapping_add(64 * (j * chunk_count + i)) as *const __m512i
                    )
                });
                let chunks = transpose_i32x16(chunks);
                for chunk in chunks {
                    states = advance_4_512(states, chunk);
                }
            }
            let last_chunk = _mm512_i32gather_epi32::<1>(
                _mm512_mullo_epi32(
                    _mm512_set1_epi32(64 * chunk_count as i32),
                    _mm512_set_epi32(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1),
                ),
                bulk.as_ptr() as *const i32,
            );
            states = advance_4_512(states, last_chunk);
            let fails = _mm512_cmpeq_epi32_mask(
                _mm512_and_epi32(states, _mm512_set1_epi32(0x1f)),
                _mm512_set1_epi32(dfa_ror_offset(ForwardDfa::Fail) as i32),
            );
            if fails != 0 {
                return false;
            }
        }
        bulk = &bulk[1024 * chunk_count..];
        state = dfa_ror_offset(ForwardDfa::Sync);
    }
    for byte in bulk {
        state = ROR_CLASS_LUT[CLASS_LUT[*byte as usize] as usize].rotate_right(state);
    }
    (state & 0x1f) == dfa_ror_offset(ForwardDfa::Ok)
}
pub fn validate_256_aligned(data: &[u8]) -> bool {
    let mut state = dfa_ror_offset(ForwardDfa::Ok);
    let (preamble, mut bulk) = data.split_at(data.len().min(data.as_ptr().align_offset(32)));
    for byte in preamble {
        state = ROR_CLASS_LUT[CLASS_LUT[*byte as usize] as usize].rotate_right(state);
    }
    if bulk.len() >= 260 {
        let chunk_count = (bulk.len() - 4) / 256;
        unsafe {
            let mut states = _mm256_set1_epi32(dfa_ror_offset(ForwardDfa::Sync) as i32);
            states = _mm256_mask_set1_epi32(states, 1, state as i32);
            for i in 0..chunk_count {
                let chunks = array::from_fn(|j| {
                    _mm256_load_si256(
                        bulk.as_ptr().wrapping_add(32 * (j * chunk_count + i)) as *const __m256i
                    )
                });
                let chunks = transpose_i32x8(chunks);
                for chunk in chunks {
                    states = advance_4_256(states, chunk);
                }
            }
            let last_chunk = _mm256_i32gather_epi32::<1>(
                bulk.as_ptr() as *const i32,
                _mm256_mullo_epi32(
                    _mm256_set1_epi32(32 * chunk_count as i32),
                    _mm256_set_epi32(8, 7, 6, 5, 4, 3, 2, 1),
                ),
            );
            states = advance_4_256(states, last_chunk);
            let fails = _mm256_cmpeq_epi32_mask(
                _mm256_and_si256(states, _mm256_set1_epi32(0x1f)),
                _mm256_set1_epi32(dfa_ror_offset(ForwardDfa::Fail) as i32),
            );
            if fails != 0 {
                return false;
            }
        }
        bulk = &bulk[256 * chunk_count..];
        state = dfa_ror_offset(ForwardDfa::Sync);
    }
    for byte in bulk {
        state = ROR_CLASS_LUT[CLASS_LUT[*byte as usize] as usize].rotate_right(state);
    }
    (state & 0x1f) == dfa_ror_offset(ForwardDfa::Ok)
}
pub fn validate_256_aligned_doubled(data: &[u8]) -> bool {
    let mut state = dfa_ror_offset(ForwardDfa::Ok);
    let (preamble, mut bulk) = data.split_at(data.len().min(data.as_ptr().align_offset(32)));
    for byte in preamble {
        state = ROR_CLASS_LUT[CLASS_LUT[*byte as usize] as usize].rotate_right(state);
    }
    if bulk.len() >= 516 {
        let chunk_count = (bulk.len() - 4) / 512;
        unsafe {
            let mut states1 = _mm256_set1_epi32(dfa_ror_offset(ForwardDfa::Sync) as i32);
            states1 = _mm256_mask_set1_epi32(states1, 1, state as i32);
            let mut states2 = _mm256_set1_epi32(dfa_ror_offset(ForwardDfa::Sync) as i32);
            for i in 0..chunk_count {
                let chunks1 = transpose_i32x8(array::from_fn(|j| {
                    _mm256_load_si256(
                        bulk.as_ptr().wrapping_add(32 * (j * chunk_count + i)) as *const __m256i
                    )
                }));
                let chunks2 = transpose_i32x8(array::from_fn(|j| {
                    _mm256_load_si256(bulk.as_ptr().wrapping_add(32 * ((j + 8) * chunk_count + i))
                        as *const __m256i)
                }));
                for chunk in chunks1 {
                    states1 = advance_4_256(states1, chunk);
                }
                for chunk in chunks2 {
                    states2 = advance_4_256(states2, chunk);
                }
            }

            let last_chunk1 = _mm256_i32gather_epi32::<1>(
                bulk.as_ptr() as *const i32,
                _mm256_mullo_epi32(
                    _mm256_set1_epi32(32 * chunk_count as i32),
                    _mm256_set_epi32(8, 7, 6, 5, 4, 3, 2, 1),
                ),
            );
            states1 = advance_4_256(states1, last_chunk1);
            let last_chunk2 = _mm256_i32gather_epi32::<1>(
                bulk.as_ptr() as *const i32,
                _mm256_mullo_epi32(
                    _mm256_set1_epi32(32 * chunk_count as i32),
                    _mm256_set_epi32(16, 15, 14, 13, 12, 11, 10, 9),
                ),
            );
            states2 = advance_4_256(states2, last_chunk2);

            let state_mask = _mm256_set1_epi32(0x1f);
            let fails = _mm256_set1_epi32(dfa_ror_offset(ForwardDfa::Fail) as i32);
            let fails1 = _mm256_cmpeq_epi32_mask(_mm256_and_si256(states1, state_mask), fails);
            let fails2 = _mm256_cmpeq_epi32_mask(_mm256_and_si256(states2, state_mask), fails);
            if fails1 != 0 || fails2 != 0 {
                return false;
            }
        }
        bulk = &bulk[512 * chunk_count..];
        state = dfa_ror_offset(ForwardDfa::Sync);
    }
    for byte in bulk {
        state = ROR_CLASS_LUT[CLASS_LUT[*byte as usize] as usize].rotate_right(state);
    }
    (state & 0x1f) == dfa_ror_offset(ForwardDfa::Ok)
}

#[inline]
unsafe fn advance_4_512(mut states: __m512i, input: __m512i) -> __m512i {
    let c_lut1 = _mm512_loadu_epi8(&CLASS_LUT[128] as *const u8 as *const i8);
    let c_lut2 = _mm512_loadu_epi8(&CLASS_LUT[192] as *const u8 as *const i8);
    let t_lut = _mm512_loadu_epi32(ROR_CLASS_LUT.as_ptr() as *const i32);
    let ascii = _mm512_movepi8_mask(input);
    let classes = _mm512_maskz_permutex2var_epi8(ascii, c_lut1, input, c_lut2);
    let transitions = _mm512_permutexvar_epi32(classes, t_lut);
    states = _mm512_rorv_epi32(transitions, states);
    let transitions = _mm512_permutexvar_epi32(_mm512_srli_epi32(classes, 8), t_lut);
    states = _mm512_rorv_epi32(transitions, states);
    let transitions = _mm512_permutexvar_epi32(_mm512_srli_epi32(classes, 16), t_lut);
    states = _mm512_rorv_epi32(transitions, states);
    let transitions = _mm512_permutexvar_epi32(_mm512_srli_epi32(classes, 24), t_lut);
    states = _mm512_rorv_epi32(transitions, states);
    states
}

#[inline]
unsafe fn advance_4_256(mut states: __m256i, input: __m256i) -> __m256i {
    let c_lut1 = _mm512_loadu_epi8(&CLASS_LUT[128] as *const u8 as *const i8);
    let c_lut2 = _mm512_loadu_epi8(&CLASS_LUT[192] as *const u8 as *const i8);
    let t_lut1 = _mm256_loadu_epi32(&ROR_CLASS_LUT[0] as *const u32 as *const i32);
    let t_lut2 = _mm256_loadu_epi32(&ROR_CLASS_LUT[8] as *const u32 as *const i32);
    let ascii = _mm256_movepi8_mask(input);
    let classes = _mm512_castsi512_si256(_mm512_maskz_permutex2var_epi8(
        ascii.into(),
        c_lut1,
        _mm512_zextsi256_si512(input),
        c_lut2,
    ));
    let transitions = _mm256_permutex2var_epi32(t_lut1, classes, t_lut2);
    states = _mm256_rorv_epi32(transitions, states);
    let transitions = _mm256_permutex2var_epi32(t_lut1, _mm256_srli_epi32(classes, 8), t_lut2);
    states = _mm256_rorv_epi32(transitions, states);
    let transitions = _mm256_permutex2var_epi32(t_lut1, _mm256_srli_epi32(classes, 16), t_lut2);
    states = _mm256_rorv_epi32(transitions, states);
    let transitions = _mm256_permutex2var_epi32(t_lut1, _mm256_srli_epi32(classes, 24), t_lut2);
    states = _mm256_rorv_epi32(transitions, states);
    states
}
