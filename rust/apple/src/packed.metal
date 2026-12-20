// MLX supplies the typed device buffers and Metal function signature.
// One group owns one query and one query head. Read only QSA winners and
// the unfinished causal block from the packed history in unified memory.
constexpr uint LANES = 32;
constexpr uint PARTS = 8;
constexpr uint N = WIDTH / LANES;
constexpr uint PER_WORD = 32 / BITS;
const uint lane = thread_index_in_simdgroup;
const uint part = simdgroup_index_in_threadgroup;
const uint pos = threadgroup_position_in_grid.y;
const uint head = threadgroup_position_in_grid.z;
const uint head_kv = head / REPEATS;
const uint end = info[0] - info[1] + pos + 1;
const uint full = end / RATIO;
const bool sparse = SPARSE && full > PICKS;
const uint count = sparse ? PICKS * RATIO + end % RATIO : end;
const uint q_base = (head * info[1] + pos) * WIDTH;
const float scale = factor[0];
threadgroup float partial[PARTS * WIDTH];
threadgroup float peaks[PARTS];
threadgroup float masses[PARTS];
float query[N];
float acc[N];
for (uint i=0; i<N; ++i) {
    query[i] = float(q[q_base + lane*N + i]) * scale;
    acc[i] = 0.0f;
}
float peak = -INFINITY;
float mass = 0.0f;
for (uint j=part; j<count; j+=PARTS) {
    uint token = j;
    if (sparse) {
        if (j < PICKS*RATIO) {
            int chosen = picks[pos*PICKS + j/RATIO];
            if (chosen < 0 || uint(chosen) >= full) continue;
            token = uint(chosen)*RATIO + j%RATIO;
        } else {
            token = full*RATIO + j - PICKS*RATIO;
        }
    }
    const ulong base = (ulong(head_kv) * info[2] + token) * WIDTH + lane*N;
    float dot = 0.0f;
    float value[N];
    for (uint i=0; i<N; ++i) {
        // At width 192 a lane can span two different 64-element groups.
        const ulong group = (base+i) / 64;
        const float sk = float(ks[group]), bk = float(kb[group]);
        const float sv = float(vs[group]), bv = float(vb[group]);
        const ulong word = (base+i) / PER_WORD;
        const uint shift = uint((base+i) % PER_WORD) * BITS;
        const uint mask = (1u<<BITS)-1u;
        float key = fma(float((kw[word] >> shift) & mask), sk, bk);
        value[i] = fma(float((vw[word] >> shift) & mask), sv, bv);
        dot = fma(query[i], key, dot);
    }
    const float score = simd_sum(dot);
    const float next = max(peak,score);
    const float keep = exp(peak-next), add = exp(score-next);
    mass = fma(mass,keep,add);
    for (uint i=0; i<N; ++i) acc[i] = fma(acc[i],keep,value[i]*add);
    peak = next;
}
if (lane==0) {
    peaks[part]=peak;
    masses[part]=mass;
}
for (uint i=0; i<N; ++i) partial[part*WIDTH + lane*N + i] = acc[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
// Combine partial softmaxes in the coordinate system of the largest score.
const uint dim = part*LANES + lane;
if (dim < WIDTH) {
    float biggest = peaks[0];
    for (uint s=1; s<PARTS; ++s) biggest = max(biggest,peaks[s]);
    float denom = 0.0f, numer = 0.0f;
    for (uint s=0; s<PARTS; ++s) {
        const float w = masses[s] == 0.0f ? 0.0f : exp(peaks[s]-biggest);
        denom = fma(masses[s],w,denom);
        numer = fma(partial[s*WIDTH + dim],w,numer);
    }
    out[q_base+dim] = T(numer / denom);
}
