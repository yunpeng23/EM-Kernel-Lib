#pragma once
using R = REAL_TYPE;

template <int N> struct LinalgComplex2;
template <> struct LinalgComplex2<4> { using type = float2; };
template <> struct LinalgComplex2<8> { using type = double2; };
using C = typename LinalgComplex2<sizeof(R)>::type;
