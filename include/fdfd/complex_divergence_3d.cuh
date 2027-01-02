#pragma once
using R = REAL_TYPE;

template <int N> struct FdfdComplex2;
template <> struct FdfdComplex2<4> { using type = float2; };
template <> struct FdfdComplex2<8> { using type = double2; };
using C = typename FdfdComplex2<sizeof(R)>::type;
