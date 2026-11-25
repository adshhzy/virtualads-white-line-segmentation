// Parallel, projection-guided white line evidence. A block samples one
// normal profile. Each lattice point tests both sides of a bright stripe.
constexpr int MAX_PROFILES = 160, OFFSETS = 65;
constexpr int PROFILE_HALF = 64;

struct LinePlan {
    float x, y, dx, dy, length, width0, width1, radius, max_slope;
    float min_contrast, min_span, min_support;
    int profiles;
};
static_assert(sizeof(LinePlan) == 52);

__device__ __forceinline__ float luminance(const unsigned char *bgr, int pixel)
{
    auto color = bgr + 3 * pixel;
    return .114f * color[0] + .587f * color[1] + .299f * color[2];
}

__device__ float sample_pixel(const unsigned char *bgr, const unsigned char *blocked,
                              int width, int height, float x, float y)
{
    if (x < 0 || y < 0 || x > width - 1 || y > height - 1) return -1.f;
    int x0 = int(x), y0 = int(y), x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1);
    float tx = x - x0, ty = y - y0;
    int a = y0*width+x0, b = y0*width+x1, c = y1*width+x0, d = y1*width+x1;
    if (blocked && (blocked[a] || (tx > .001f && blocked[b]) ||
                    (ty > .001f && (blocked[c] || (tx > .001f && blocked[d]))))) return -1.f;
    float va = luminance(bgr, a), vb = luminance(bgr, b);
    float vc = luminance(bgr, c), vd = luminance(bgr, d);
    return (1.f-ty)*(va+tx*(vb-va)) + ty*(vc+tx*(vd-vc));
}

__device__ __forceinline__ float normal_sample(const float *signal, float inverse_step, float offset)
{
    float sample = fminf(2*PROFILE_HALF-.0001f, fmaxf(0.f, offset * inverse_step + PROFILE_HALF));
    int index = int(sample);
    float a = signal[index], b = signal[index+1];
    if (a < 0 || b < 0) return -1.f;
    return a + (sample-index)*(b-a);
}

__device__ float stripe_score(const float *signal, float inv, float centre, float width, float min_contrast)
{
    const float inner = .24f * width;
    const float outer = fmaxf(1.25f, .68f * width + .25f);
    const float beyond = outer + fminf(2.5f, .25f*width + .5f);
    const float middle = normal_sample(signal, inv, centre);
    const float inside_a = normal_sample(signal, inv, centre-inner);
    const float inside_b = normal_sample(signal, inv, centre+inner);
    const float a = normal_sample(signal, inv, centre-outer);
    const float b = normal_sample(signal, inv, centre+outer);
    const float far_a = normal_sample(signal, inv, centre-beyond);
    const float far_b = normal_sample(signal, inv, centre+beyond);
    if (fminf(middle, fminf(fminf(inside_a, inside_b), fminf(fminf(a, b), fminf(far_a, far_b)))) < 0)
        return 0.f;
    const float base_a = .75f*a+.25f*far_a, base_b = .75f*b+.25f*far_b;
    // A step or shadow boundary cannot supply the opposite-polarity edge.
    const float response = fminf(.7f*inside_a+.3f*middle-base_a, .7f*inside_b+.3f*middle-base_b);
    const float floor = min_contrast + .10f * (fabsf(a-far_a)+fabsf(b-far_b));
    const float contrast = fmaxf(0.f, response-floor);
    return contrast/(contrast+45.f);
}

extern "C" __global__ void parallel_profiles(const unsigned char *bgr, const unsigned char *blocked,
                                  int image_width, int image_height, const LinePlan *plans, float *responses)
{
    const LinePlan plan = plans[blockIdx.y];
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= plan.profiles) return;
    const float t = float(row) / (plan.profiles-1), along = plan.length*t;
    const float x = plan.x + plan.dx*along, y = plan.y + plan.dy*along;
    const float width = fmaxf(1.4f, plan.width0 + t*(plan.width1-plan.width0));
    const float step = fmaxf(.5f, (plan.radius + width + 4.f)/(PROFILE_HALF-1));
    __shared__ float signal[2*PROFILE_HALF+1];
    for (int k = lane; k <= 2*PROFILE_HALF; k += blockDim.x) {
        float normal = (k-PROFILE_HALF)*step;
        signal[k] = sample_pixel(bgr, blocked, image_width, image_height,
                                 x-plan.dy*normal, y+plan.dx*normal);
    }
    __syncthreads();
    if (lane >= OFFSETS) return;
    const float normal = plan.radius * (2.f * lane/(OFFSETS-1) - 1.f);
    const float inv = 1.f/step;
    const float narrow = stripe_score(signal, inv, normal, .8f*width, plan.min_contrast);
    const float match = stripe_score(signal, inv, normal, width, plan.min_contrast);
    const float wide = stripe_score(signal, inv, normal, 1.22f*width, plan.min_contrast);
    responses[(blockIdx.y*MAX_PROFILES+row)*OFFSETS+lane] = fmaxf(match, .90f*fmaxf(narrow, wide));
}
