// GPU-native position-only consensus, concatenated after the sampling source.
// Requires MAX_PROFILES, OFFSETS and LinePlan from that source. No LSD region
// growing, width feedback, temporal state or host-side reductions occur here.
// parallel_vote: grid=(parents*VOTE_COUNT,1,1), block=(64,1,1).
// parallel_fit:  grid=(parents,1,1), block=(128,1,1).
// Position model is normal_offset(t) = midpoint + end_delta*(t-.5).

constexpr int VOTE_SIDE = 33;
constexpr int VOTE_COUNT = VOTE_SIDE * VOTE_SIDE;
constexpr int PF_VOTE_LANES = 64;
constexpr int PF_FIT_LANES = 128;
constexpr int PF_REFINEMENTS = 3;
constexpr int PF_MIN_INLIERS = 6;
constexpr float PF_MIN_RESPONSE = .06f;
constexpr float PF_RESPONSE_CAP = .9f;
constexpr float PF_QUARTER_CAP = .45f;
constexpr float PF_HUBER_PX = 1.25f;
constexpr float PF_INLIER_PX = 2.f;
constexpr float PF_LOCAL_SEARCH_PX = 1.5f;
constexpr float PF_AMBIGUITY_DISTANCE_PX = 2.5f;
constexpr float PF_AMBIGUITY_RATIO = .97f;
constexpr float PF_MIN_CONFIDENCE = .15f;

__device__ __forceinline__ float pf_clamp(float value, float low, float high)
{
    return fminf(high, fmaxf(low, value));
}

__device__ __forceinline__ float pf_read(const float *row, int index)
{
    if (index < 0 || index >= OFFSETS) return 0.f;
    const float value = row[index];
    return isfinite(value) ? pf_clamp(value, 0.f, 1.f) : 0.f;
}

__device__ __forceinline__ float pf_response(const float *row, float normal, float radius)
{
    if (normal < -radius || normal > radius) return 0.f;
    const float index = (normal + radius) * float(OFFSETS-1) / (2.f*radius);
    const int left = int(floorf(index));
    const float fraction = index - float(left);
    return pf_read(row, left)*(1.f-fraction) + pf_read(row, left+1)*fraction;
}

__device__ __forceinline__ void pf_endpoints(int candidate, float radius, float &a, float &b)
{
    a = -radius + (2.f*radius/float(VOTE_SIDE-1))*float(candidate / VOTE_SIDE);
    b = -radius + (2.f*radius/float(VOTE_SIDE-1))*float(candidate % VOTE_SIDE);
}

extern "C" __global__ void parallel_vote(const LinePlan *plans, const float *response, float *votes)
{
    const int parent = blockIdx.x / VOTE_COUNT;
    const int candidate = blockIdx.x % VOTE_COUNT;
    const int lane = threadIdx.x;
    const LinePlan plan = plans[parent];
    float a, b;
    pf_endpoints(candidate, plan.radius, a, b);
    if (plan.profiles < PF_MIN_INLIERS || plan.profiles > MAX_PROFILES ||
        !(plan.radius > 0.f) || !(plan.length > 0.f) || !(plan.max_slope > 0.f) ||
        fabsf(b-a) > plan.max_slope*plan.length) {
        if (lane == 0) votes[parent*VOTE_COUNT+candidate] = -1.f;
        return;
    }
    const float *parent_response = response + parent*MAX_PROFILES*OFFSETS;
    __shared__ float quarter[4][PF_VOTE_LANES];
    __shared__ int supported[PF_VOTE_LANES];
    float sums[4] = {0.f, 0.f, 0.f, 0.f};
    int count = 0;
    const float tolerance = plan.radius / float(OFFSETS-1);
    for (int i = lane; i < plan.profiles; i += PF_VOTE_LANES) {
        const float t = float(i) / float(plan.profiles-1);
        const float normal = a + (b-a)*t;
        const float *row = parent_response + i*OFFSETS;
        // Half a profile-grid step accommodates a peak between hypotheses.
        const float q = fmaxf(pf_response(row, normal, plan.radius),
            fmaxf(pf_response(row, normal-tolerance, plan.radius),
                  pf_response(row, normal+tolerance, plan.radius)));
        if (q >= PF_MIN_RESPONSE) {
            sums[min(3, i*4/plan.profiles)] += fminf(q, PF_RESPONSE_CAP);
            ++count;
        }
    }
    for (int q = 0; q < 4; ++q) quarter[q][lane] = sums[q];
    supported[lane] = count;
    __syncthreads();
    for (int step = PF_VOTE_LANES/2; step; step /= 2) {
        if (lane < step) {
            for (int q = 0; q < 4; ++q) quarter[q][lane] += quarter[q][lane+step];
            supported[lane] += supported[lane+step];
        }
        __syncthreads();
    }
    if (lane != 0) return;
    if (supported[0] < PF_MIN_INLIERS ||
        float(supported[0]) < plan.min_support*float(plan.profiles)) {
        votes[parent*VOTE_COUNT+candidate] = -1.f;
        return;
    }
    float score = 0.f;
    for (int q = 0; q < 4; ++q) {
        const int first = (q*plan.profiles+3)/4;
        const int last = ((q+1)*plan.profiles+3)/4;
        const float average = quarter[q][0]/float(max(1, last-first));
        score += (fminf(average, PF_QUARTER_CAP)+.35f*fmaxf(0.f, average-PF_QUARTER_CAP))*.25f;
    }
    // Mild geometric preferences only break similarly supported hypotheses.
    // Their scale is small compared with a supported stripe's [0,1] response.
    score -= .006f*(fabsf(a)+fabsf(b))/(2.f*plan.radius);
    score -= .004f*fabsf(b-a)/(plan.max_slope*plan.length);
    votes[parent*VOTE_COUNT+candidate] = score;
}

__device__ __forceinline__ void pf_reduce_sums(float sums[6][PF_FIT_LANES], int lane)
{
    __syncthreads();
    for (int step = PF_FIT_LANES/2; step; step /= 2) {
        if (lane < step)
            for (int k = 0; k < 6; ++k) sums[k][lane] += sums[k][lane+step];
        __syncthreads();
    }
}

extern "C" __global__ void parallel_fit(const LinePlan *plans, const float *response,
                                         const float *votes, float *output)
{
    const int parent = blockIdx.x, lane = threadIdx.x;
    const LinePlan plan = plans[parent];
    float *out = output + parent*12;
    const float *parent_response = response + parent*MAX_PROFILES*OFFSETS;
    const float *parent_votes = votes + parent*VOTE_COUNT;
    __shared__ float best_value[PF_FIT_LANES];
    __shared__ int best_index[PF_FIT_LANES];
    __shared__ float peaks[MAX_PROFILES], qualities[MAX_PROFILES];
    __shared__ float sums[6][PF_FIT_LANES];
    __shared__ int counts[PF_FIT_LANES], firsts[PF_FIT_LANES], lasts[PF_FIT_LANES], masks[PF_FIT_LANES];
    __shared__ float center, delta, winning_score;
    __shared__ int reject;
    if (lane == 0) {
        for (int k = 0; k < 12; ++k) out[k] = 0.f;
        out[7] = 1.f;
        reject = 0;
    }
    if (plan.profiles < PF_MIN_INLIERS || plan.profiles > MAX_PROFILES ||
        !(plan.radius > 0.f) || !(plan.length > 0.f) || !(plan.max_slope > 0.f)) return;
    float best = -1.f;
    int index = 0;
    for (int k = lane; k < VOTE_COUNT; k += PF_FIT_LANES) {
        const float value = parent_votes[k];
        if (value > best || (value == best && k < index)) { best = value; index = k; }
    }
    best_value[lane] = best;
    best_index[lane] = index;
    __syncthreads();
    for (int step = PF_FIT_LANES/2; step; step /= 2) {
        if (lane < step && (best_value[lane+step] > best_value[lane] ||
                (best_value[lane+step] == best_value[lane] && best_index[lane+step] < best_index[lane]))) {
            best_value[lane] = best_value[lane+step];
            best_index[lane] = best_index[lane+step];
        }
        __syncthreads();
    }
    if (lane == 0) {
        float a, b;
        pf_endpoints(best_index[0], plan.radius, a, b);
        center = (a+b)*.5f;
        delta = b-a;
        winning_score = best_value[0];
        out[11] = winning_score;
        if (!(winning_score > 0.f)) reject = 1;
    }
    __syncthreads();
    if (reject) return;

    // A distinct hypothesis must differ over the line, not merely at one end.
    // The RMS endpoint interpolation distance excludes adjacent grid aliases.
    const float initial_a = center-.5f*delta, initial_b = center+.5f*delta;
    const float separation = fmaxf(PF_AMBIGUITY_DISTANCE_PX,
                                  4.f*plan.radius/float(VOTE_SIDE-1));
    float second = -1.f;
    for (int k = lane; k < VOTE_COUNT; k += PF_FIT_LANES) {
        float a, b;
        pf_endpoints(k, plan.radius, a, b);
        a -= initial_a;
        b -= initial_b;
        if ((a*a+a*b+b*b)/3.f >= separation*separation)
            second = fmaxf(second, parent_votes[k]);
    }
    best_value[lane] = second;
    __syncthreads();
    for (int step = PF_FIT_LANES/2; step; step /= 2) {
        if (lane < step) best_value[lane] = fmaxf(best_value[lane], best_value[lane+step]);
        __syncthreads();
    }
    if (lane == 0 && best_value[0] >= PF_AMBIGUITY_RATIO*winning_score) {
        out[7] = 2.f;
        reject = 1;
    }
    __syncthreads();
    if (reject) return;

    const float grid_step = 2.f*plan.radius/float(OFFSETS-1);
    const float search = fmaxf(PF_LOCAL_SEARCH_PX, 2.f*grid_step);
    for (int i = lane; i < plan.profiles; i += PF_FIT_LANES) {
        const float t = float(i)/float(plan.profiles-1);
        const float predicted = center + delta*(t-.5f);
        const float *row = parent_response+i*OFFSETS;
        const int low = max(1, int(ceilf((predicted-search+plan.radius)/grid_step)));
        const int high = min(OFFSETS-2, int(floorf((predicted+search+plan.radius)/grid_step)));
        float peak_score = -1.f;
        int peak_index = -1;
        for (int j = low; j <= high; ++j) {
            const float q = pf_read(row, j);
            if (q < PF_MIN_RESPONSE) continue;
            const float position = -plan.radius+grid_step*float(j);
            const float score = q-.02f*fabsf(position-predicted)/search;
            if (score > peak_score) { peak_score = score; peak_index = j; }
        }
        qualities[i] = 0.f;
        peaks[i] = predicted;
        if (peak_index >= 0) {
            const float left = pf_read(row, peak_index-1);
            const float peak = pf_read(row, peak_index);
            const float right = pf_read(row, peak_index+1);
            const float curvature = left-2.f*peak+right;
            float shift = 0.f;
            if (curvature < -1e-5f)
                shift = pf_clamp(.5f*(left-right)/curvature, -.5f, .5f);
            peaks[i] = -plan.radius+grid_step*(float(peak_index)+shift);
            qualities[i] = peak;
        }
    }
    __syncthreads();

    for (int iteration = 0; iteration < PF_REFINEMENTS; ++iteration) {
        float values[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = lane; i < plan.profiles; i += PF_FIT_LANES) {
            if (qualities[i] < PF_MIN_RESPONSE) continue;
            const float x = float(i)/float(plan.profiles-1)-.5f;
            const float y = peaks[i];
            const float residual = fabsf(y-center-delta*x);
            const float weight = fminf(qualities[i], PF_RESPONSE_CAP)*
                fminf(1.f, PF_HUBER_PX/fmaxf(residual, 1e-6f));
            values[0] += weight;
            values[1] += weight*x;
            values[2] += weight*x*x;
            values[3] += weight*y;
            values[4] += weight*x*y;
        }
        for (int k = 0; k < 6; ++k) sums[k][lane] = values[k];
        pf_reduce_sums(sums, lane);
        if (lane == 0) {
            const float determinant = sums[0][0]*sums[2][0]-sums[1][0]*sums[1][0];
            if (!(determinant > 1e-8f)) { reject = 1; out[7] = 4.f; }
            else {
                center = (sums[2][0]*sums[3][0]-sums[1][0]*sums[4][0])/determinant;
                delta = (sums[0][0]*sums[4][0]-sums[1][0]*sums[3][0])/determinant;
            }
        }
        __syncthreads();
        if (reject) return;
    }

    float values[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int count = 0, first = MAX_PROFILES, last = -1, mask = 0;
    for (int i = lane; i < plan.profiles; i += PF_FIT_LANES) {
        if (qualities[i] < PF_MIN_RESPONSE) continue;
        const float x = float(i)/float(plan.profiles-1)-.5f;
        const float residual = peaks[i]-center-delta*x;
        if (fabsf(residual) > PF_INLIER_PX) continue;
        const float weight = fminf(qualities[i], PF_RESPONSE_CAP);
        values[0] += weight;
        values[1] += weight*x;
        values[2] += weight*x*x;
        values[3] += weight*residual*residual;
        values[4] += qualities[i];
        ++count;
        first = min(first, i);
        last = max(last, i);
        mask |= 1 << min(3, i*4/plan.profiles);
    }
    for (int k = 0; k < 6; ++k) sums[k][lane] = values[k];
    counts[lane] = count; firsts[lane] = first; lasts[lane] = last; masks[lane] = mask;
    pf_reduce_sums(sums, lane);
    for (int step = PF_FIT_LANES/2; step; step /= 2) {
        if (lane < step) {
            counts[lane] += counts[lane+step];
            firsts[lane] = min(firsts[lane], firsts[lane+step]);
            lasts[lane] = max(lasts[lane], lasts[lane+step]);
            masks[lane] |= masks[lane+step];
        }
        __syncthreads();
    }
    if (lane != 0) return;
    const float support = float(counts[0])/float(plan.profiles);
    const float span = counts[0] > 1 ? float(lasts[0]-firsts[0])*plan.length/float(plan.profiles-1) : 0.f;
    const float rms = sums[0][0] > 0.f ? sqrtf(sums[3][0]/sums[0][0]) : 0.f;
    out[0] = center-.5f*delta; out[1] = center+.5f*delta;
    out[3] = support; out[4] = rms; out[5] = span; out[6] = float(counts[0]);
    if (counts[0] < PF_MIN_INLIERS || support < plan.min_support || span < plan.min_span) return;
    if (!isfinite(center) || !isfinite(delta) || fabsf(out[0]) > plan.radius ||
        fabsf(out[1]) > plan.radius || fabsf(delta) > plan.max_slope*plan.length) {
        out[7] = 3.f;
        return;
    }
    const float average = sums[4][0]/float(counts[0]);
    const float confidence = (average/(average+.2f))*sqrtf(fminf(1.f,span/plan.length))*
        fminf(1.f,support/.5f)*expf(-rms/2.f);
    if (!(confidence >= PF_MIN_CONFIDENCE)) return;
    out[2] = confidence; out[7] = 0.f;

    // Conservative block-effective covariance for endpoint offsets. This is
    // conditional on selected image evidence, not a calibrated probability.
    const float determinant = sums[0][0]*sums[2][0]-sums[1][0]*sums[1][0];
    if (determinant > 1e-8f) {
        const float blocks = float(__popc(unsigned(masks[0])));
        const float factor = fmaxf(.1225f, rms*rms)*sums[0][0]/fmaxf(1.f,blocks)/determinant;
        const float v00 = sums[2][0]*factor, v01 = -sums[1][0]*factor, v11 = sums[0][0]*factor;
        out[8] = fmaxf(0.f, v00-v01+.25f*v11);
        out[9] = v00-.25f*v11;
        out[10] = fmaxf(0.f, v00+v01+.25f*v11);
    }
}
