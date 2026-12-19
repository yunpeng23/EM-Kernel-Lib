#pragma once

// Linear offset of the adjacent sample on a periodic axis, including length one.
__device__ inline long long previous_edge(long long q, long long pitch, long long length) {
    return q % (pitch * length) < pitch ? q + pitch * (length - 1) : q - pitch;
}
