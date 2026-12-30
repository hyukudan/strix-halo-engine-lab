#include "strix/tinyasr/frontend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace strix::tinyasr {
namespace {

constexpr double kPi = 3.14159265358979323846;

void set_error(std::string* error, const std::string& msg) {
    if (error) *error = msg;
}

std::uint16_t read_le_u16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

std::uint32_t read_le_u32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

std::int16_t read_le_i16(const std::uint8_t* p) noexcept {
    return static_cast<std::int16_t>(read_le_u16(p));
}

std::int32_t read_le_i24(const std::uint8_t* p) noexcept {
    std::uint32_t v = static_cast<std::uint32_t>(p[0]) |
                      (static_cast<std::uint32_t>(p[1]) << 8) |
                      (static_cast<std::uint32_t>(p[2]) << 16);
    if (v & 0x00800000u) {
        v |= 0xFF000000u;  // Sign-extend from bit 23.
    }
    return static_cast<std::int32_t>(v);
}

std::int32_t read_le_i32(const std::uint8_t* p) noexcept {
    return static_cast<std::int32_t>(read_le_u32(p));
}

float read_le_f32(const std::uint8_t* p) noexcept {
    const std::uint32_t bits = read_le_u32(p);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

// Symmetric half-sample reflection index (Kaldi/Lhotse reflect padding: -1 -> 0, len -> len-1).
// Exact O(1) for any len >= 1.
std::size_t reflect_index(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) {
        return 0;
    }
    const std::ptrdiff_t period = static_cast<std::ptrdiff_t>(2 * len);
    std::ptrdiff_t r = idx % period;
    if (r < 0) {
        r += period;
    }
    if (r >= static_cast<std::ptrdiff_t>(len)) {
        r = period - 1 - r;
    }
    return static_cast<std::size_t>(r);
}

// Modified Bessel function of the first kind, order 0 (for Kaiser window).
double bessel_i0(double x) noexcept {
    double sum = 1.0;
    double term = 1.0;
    const double half_x_sq = 0.25 * x * x;
    for (int k = 1; k <= 30; ++k) {
        term *= half_x_sq / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term <= sum * 1e-15) {
            break;
        }
    }
    return sum;
}

void append_le_u16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
}

void append_le_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

void append_fourcc(std::vector<std::uint8_t>& out, const char* tag) {
    out.push_back(static_cast<std::uint8_t>(tag[0]));
    out.push_back(static_cast<std::uint8_t>(tag[1]));
    out.push_back(static_cast<std::uint8_t>(tag[2]));
    out.push_back(static_cast<std::uint8_t>(tag[3]));
}

float rms_to_db(float rms) noexcept {
    constexpr float kMinRms = 1e-5f;  // -100 dB
    return 20.0f * std::log10(std::max(rms, kMinRms));
}

}  // namespace

bool load_wav_from_memory(const std::uint8_t* data, std::size_t size, AudioBuffer& out, std::string* error) {
    out = {};
    if (!data || size < 12) {
        set_error(error, "WAV buffer too small");
        return false;
    }
    if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        set_error(error, "Invalid RIFF/WAVE header");
        return false;
    }

    bool have_fmt = false;
    bool have_data = false;
    std::uint16_t audio_format = 0;
    std::uint16_t num_channels = 0;
    std::uint32_t sample_rate = 0;
    std::uint16_t bits_per_sample = 0;
    std::uint16_t block_align = 0;
    const std::uint8_t* pcm_ptr = nullptr;
    std::uint32_t pcm_size = 0;

    std::size_t pos = 12;
    while (pos + 8 <= size) {
        const std::uint8_t* chunk_id = data + pos;
        const std::uint32_t chunk_size = read_le_u32(data + pos + 4);
        const std::size_t payload_pos = pos + 8;
        if (payload_pos + chunk_size > size) {
            set_error(error, "Truncated WAV chunk");
            return false;
        }

        if (std::memcmp(chunk_id, "fmt ", 4) == 0) {
            if (chunk_size < 16) {
                set_error(error, "Invalid WAV fmt chunk size");
                return false;
            }
            const std::uint8_t* f = data + payload_pos;
            audio_format = read_le_u16(f + 0);
            num_channels = read_le_u16(f + 2);
            sample_rate = read_le_u32(f + 4);
            block_align = read_le_u16(f + 12);
            bits_per_sample = read_le_u16(f + 14);
            if (audio_format == 0xFFFEu && chunk_size >= 40) {
                // WAVE_FORMAT_EXTENSIBLE: first 2 bytes of SubFormat GUID give the base format code.
                audio_format = read_le_u16(f + 24);
            }
            have_fmt = true;
        } else if (std::memcmp(chunk_id, "data", 4) == 0) {
            pcm_ptr = data + payload_pos;
            pcm_size = chunk_size;
            have_data = true;
        }

        // Chunks are word-aligned (padded to even size).
        pos = payload_pos + chunk_size + (chunk_size & 1u);
    }

    if (!have_fmt || !have_data) {
        set_error(error, "WAV missing fmt or data chunk");
        return false;
    }
    if (num_channels == 0 || sample_rate == 0) {
        set_error(error, "WAV has zero channels or sample rate");
        return false;
    }

    const bool is_pcm16 = (audio_format == 1u && bits_per_sample == 16u);
    const bool is_pcm24 = (audio_format == 1u && bits_per_sample == 24u);
    const bool is_pcm32 = (audio_format == 1u && bits_per_sample == 32u);
    const bool is_f32 = (audio_format == 3u && bits_per_sample == 32u);
    if (!is_pcm16 && !is_pcm24 && !is_pcm32 && !is_f32) {
        set_error(error,
                  "Unsupported WAV format (expected PCM 16/24/32-bit or IEEE float 32-bit; got format=" +
                      std::to_string(audio_format) + ", bits=" + std::to_string(bits_per_sample) + ")");
        return false;
    }

    const std::size_t bytes_per_sample = static_cast<std::size_t>(bits_per_sample) / 8u;
    if (bytes_per_sample == 0) {
        set_error(error, "Invalid WAV bits_per_sample");
        return false;
    }
    const std::size_t stride = (block_align > 0) ? block_align : (bytes_per_sample * num_channels);
    if (stride == 0 || stride < bytes_per_sample * num_channels) {
        set_error(error, "Invalid WAV block_align");
        return false;
    }

    const std::size_t num_frames = pcm_size / stride;
    out.sample_rate = static_cast<int>(sample_rate);
    out.samples.resize(num_frames);

    const float inv_channels = 1.0f / static_cast<float>(num_channels);
    constexpr float kInvI16 = 1.0f / 32768.0f;
    constexpr float kInvI24 = 1.0f / 8388608.0f;
    constexpr double kInvI32 = 1.0 / 2147483648.0;

    for (std::size_t i = 0; i < num_frames; ++i) {
        const std::uint8_t* frame = pcm_ptr + i * stride;
        float acc = 0.0f;
        for (std::uint16_t ch = 0; ch < num_channels; ++ch) {
            const std::uint8_t* sp = frame + ch * bytes_per_sample;
            if (is_pcm16) {
                acc += static_cast<float>(read_le_i16(sp)) * kInvI16;
            } else if (is_pcm24) {
                acc += static_cast<float>(read_le_i24(sp)) * kInvI24;
            } else if (is_pcm32) {
                acc += static_cast<float>(static_cast<double>(read_le_i32(sp)) * kInvI32);
            } else {
                acc += read_le_f32(sp);
            }
        }
        out.samples[i] = acc * inv_channels;
    }

    return true;
}

bool load_wav_file(const std::string& path, AudioBuffer& out, std::string* error) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        set_error(error, "Failed to open WAV file: " + path);
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        set_error(error, "Empty WAV file: " + path);
        return false;
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        set_error(error, "Failed to read WAV file: " + path);
        return false;
    }
    return load_wav_from_memory(buf.data(), buf.size(), out, error);
}

bool write_wav_pcm16_to_memory(const AudioBuffer& audio, std::vector<std::uint8_t>& out, std::string* error) {
    out.clear();
    if (audio.sample_rate <= 0) {
        set_error(error, "Invalid sample rate for WAV export");
        return false;
    }

    const std::uint32_t data_bytes = static_cast<std::uint32_t>(audio.samples.size() * 2u);
    const std::uint32_t riff_size = 36u + data_bytes;
    const std::uint32_t sample_rate = static_cast<std::uint32_t>(audio.sample_rate);
    const std::uint32_t byte_rate = sample_rate * 2u;

    out.reserve(44u + data_bytes);
    append_fourcc(out, "RIFF");
    append_le_u32(out, riff_size);
    append_fourcc(out, "WAVE");

    append_fourcc(out, "fmt ");
    append_le_u32(out, 16u);
    append_le_u16(out, 1u);           // PCM
    append_le_u16(out, 1u);           // Mono
    append_le_u32(out, sample_rate);
    append_le_u32(out, byte_rate);
    append_le_u16(out, 2u);           // block_align
    append_le_u16(out, 16u);          // bits_per_sample

    append_fourcc(out, "data");
    append_le_u32(out, data_bytes);

    for (float s : audio.samples) {
        const float clamped = std::clamp(s, -1.0f, 1.0f);
        const long q = std::lround(static_cast<double>(clamped) * 32767.0);
        const std::int16_t i16 = static_cast<std::int16_t>(std::clamp<long>(q, -32768L, 32767L));
        append_le_u16(out, static_cast<std::uint16_t>(i16));
    }

    return true;
}

bool write_wav_pcm16_file(const std::string& path, const AudioBuffer& audio, std::string* error) {
    std::vector<std::uint8_t> bytes;
    if (!write_wav_pcm16_to_memory(audio, bytes, error)) {
        return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        set_error(error, "Failed to open WAV output file: " + path);
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!ofs) {
        set_error(error, "Failed to write WAV output file: " + path);
        return false;
    }
    return true;
}

std::vector<float> resample_sinc(const std::vector<float>& input, int src_rate, int dst_rate) {
    if (input.empty() || src_rate <= 0 || dst_rate <= 0) {
        return {};
    }
    if (src_rate == dst_rate) {
        return input;
    }

    const double rate_ratio = static_cast<double>(dst_rate) / static_cast<double>(src_rate);
    const double step = static_cast<double>(src_rate) / static_cast<double>(dst_rate);
    const std::size_t out_len = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(static_cast<double>(input.size()) * rate_ratio)));

    // Kaiser-windowed sinc low-pass filter:
    //   - Downsampling: cutoff at 0.90 * (dst_rate / src_rate) of src Nyquist (~7.2 kHz for 16 kHz dst)
    //   - Upsampling:   cutoff at 0.90 of src Nyquist
    //   - beta = 6.5 gives ~68 dB stopband attenuation to suppress aliasing into speech bands.
    constexpr int kBaseHalfWidth = 24;
    constexpr double kBeta = 6.5;
    constexpr double kCutoffMargin = 0.90;

    const double low_ratio = std::min(1.0, rate_ratio);
    const double cutoff = kCutoffMargin * low_ratio;
    const double radius = static_cast<double>(kBaseHalfWidth) / low_ratio;
    const double inv_i0_beta = 1.0 / bessel_i0(kBeta);

    const std::size_t n_in = input.size();
    std::vector<float> out(out_len);

    for (std::size_t i = 0; i < out_len; ++i) {
        const double src_pos = static_cast<double>(i) * step;
        const std::ptrdiff_t k_min = static_cast<std::ptrdiff_t>(std::floor(src_pos - radius));
        const std::ptrdiff_t k_max = static_cast<std::ptrdiff_t>(std::ceil(src_pos + radius));

        double acc = 0.0;
        double wsum = 0.0;
        for (std::ptrdiff_t k = k_min; k <= k_max; ++k) {
            const double x = src_pos - static_cast<double>(k);
            const double u = x / radius;
            if (std::fabs(u) >= 1.0) {
                continue;
            }
            const double t = x * cutoff;
            const double sinc_val = (std::fabs(t) < 1e-12) ? 1.0 : (std::sin(kPi * t) / (kPi * t));
            const double win = bessel_i0(kBeta * std::sqrt(std::max(0.0, 1.0 - u * u))) * inv_i0_beta;
            const double w = sinc_val * win;
            const std::size_t idx = reflect_index(k, n_in);
            acc += static_cast<double>(input[idx]) * w;
            wsum += w;
        }
        out[i] = (wsum > 0.0) ? static_cast<float>(acc / wsum) : 0.0f;
    }
    return out;
}

std::vector<float> resample_linear(const std::vector<float>& input, int src_rate, int dst_rate) {
    return resample_sinc(input, src_rate, dst_rate);
}

AudioBuffer resample_to_16k(const AudioBuffer& input) {
    AudioBuffer out;
    out.sample_rate = 16000;
    out.samples = resample_sinc(input.samples, input.sample_rate, 16000);
    return out;
}

float FbankExtractor::hz_to_mel(float hz) noexcept {
    return 1127.0f * std::log1pf(hz / 700.0f);
}

float FbankExtractor::mel_to_hz(float mel) noexcept {
    return 700.0f * std::expm1f(mel / 1127.0f);
}

float FbankExtractor::mel_bin_center_hz(int bin) const noexcept {
    if (bin < 0 || static_cast<std::size_t>(bin) >= mel_centers_hz_.size()) {
        return 0.0f;
    }
    return mel_centers_hz_[static_cast<std::size_t>(bin)];
}

FbankExtractor::FbankExtractor(const FrontendConfig& config)
    : config_(config),
      frame_length_(config.frame_length_samples()),
      frame_shift_(config.frame_shift_samples()),
      fft_size_(config.fft_size()) {
    if (frame_length_ <= 0 || frame_shift_ <= 0 || fft_size_ < frame_length_ || config_.n_mels <= 0) {
        throw std::invalid_argument("Invalid FrontendConfig for FbankExtractor");
    }
    if ((fft_size_ & (fft_size_ - 1)) != 0) {
        throw std::invalid_argument("FbankExtractor requires power-of-two fft_size");
    }
    init_window();
    init_fft();
    init_mel_banks();
}

void FbankExtractor::init_window() {
    window_.resize(static_cast<std::size_t>(frame_length_));
    const double denom = static_cast<double>(frame_length_ - 1);
    const double a = (denom > 0.0) ? (2.0 * kPi / denom) : 0.0;
    for (int i = 0; i < frame_length_; ++i) {
        if (config_.use_povey_window) {
            // Kaldi Povey window: (0.5 - 0.5 * cos(a * i))^0.85
            const double hann = 0.5 - 0.5 * std::cos(a * static_cast<double>(i));
            window_[static_cast<std::size_t>(i)] = static_cast<float>(std::pow(std::max(hann, 0.0), 0.85));
        } else {
            // Hamming window: 0.54 - 0.46 * cos(a * i)
            window_[static_cast<std::size_t>(i)] =
                static_cast<float>(0.54 - 0.46 * std::cos(a * static_cast<double>(i)));
        }
    }
}

void FbankExtractor::init_fft() {
    const int n = fft_size_;
    int log_n = 0;
    while ((1 << log_n) < n) ++log_n;

    bit_reverse_.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        int x = i;
        int r = 0;
        for (int b = 0; b < log_n; ++b) {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        bit_reverse_[static_cast<std::size_t>(i)] = r;
    }

    const int half = n / 2;
    twiddle_cos_.resize(static_cast<std::size_t>(half));
    twiddle_sin_.resize(static_cast<std::size_t>(half));
    for (int k = 0; k < half; ++k) {
        const double angle = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
        twiddle_cos_[static_cast<std::size_t>(k)] = static_cast<float>(std::cos(angle));
        twiddle_sin_[static_cast<std::size_t>(k)] = static_cast<float>(std::sin(angle));
    }
}

void FbankExtractor::init_mel_banks() {
    const int num_bins = config_.n_mels;
    const int num_fft_bins = fft_size_ / 2;
    const float nyquist = 0.5f * static_cast<float>(config_.sample_rate);
    const float low_freq = config_.low_freq_hz;
    const float high_freq = (config_.high_freq_hz < 0.0f) ? (nyquist + config_.high_freq_hz) : config_.high_freq_hz;
    const float fft_bin_width = static_cast<float>(config_.sample_rate) / static_cast<float>(fft_size_);

    const float mel_low = hz_to_mel(low_freq);
    const float mel_high = hz_to_mel(high_freq);
    const float mel_delta = (mel_high - mel_low) / static_cast<float>(num_bins + 1);

    mel_filters_.resize(static_cast<std::size_t>(num_bins));
    mel_centers_hz_.resize(static_cast<std::size_t>(num_bins));

    for (int bin = 0; bin < num_bins; ++bin) {
        const float left_mel = mel_low + static_cast<float>(bin) * mel_delta;
        const float center_mel = mel_low + static_cast<float>(bin + 1) * mel_delta;
        const float right_mel = mel_low + static_cast<float>(bin + 2) * mel_delta;
        mel_centers_hz_[static_cast<std::size_t>(bin)] = mel_to_hz(center_mel);

        int first_idx = -1;
        std::vector<float> weights;
        for (int i = 0; i <= num_fft_bins; ++i) {
            const float freq = static_cast<float>(i) * fft_bin_width;
            const float mel = hz_to_mel(freq);
            if (mel > left_mel && mel < right_mel) {
                float w = 0.0f;
                if (mel <= center_mel) {
                    w = (mel - left_mel) / (center_mel - left_mel);
                } else {
                    w = (right_mel - mel) / (right_mel - center_mel);
                }
                if (first_idx < 0) first_idx = i;
                weights.push_back(w);
            } else if (first_idx >= 0) {
                break;
            }
        }
        SparseMelFilter& f = mel_filters_[static_cast<std::size_t>(bin)];
        f.offset = std::max(0, first_idx);
        f.weights = std::move(weights);
    }
}

void FbankExtractor::fft_radix2(std::vector<float>& real, std::vector<float>& imag) const {
    const int n = fft_size_;
    for (int i = 0; i < n; ++i) {
        const int j = bit_reverse_[static_cast<std::size_t>(i)];
        if (i < j) {
            std::swap(real[static_cast<std::size_t>(i)], real[static_cast<std::size_t>(j)]);
            std::swap(imag[static_cast<std::size_t>(i)], imag[static_cast<std::size_t>(j)]);
        }
    }

    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1;
        const int step = n / len;
        for (int start = 0; start < n; start += len) {
            for (int k = 0; k < half; ++k) {
                const int tw_idx = k * step;
                const float wr = twiddle_cos_[static_cast<std::size_t>(tw_idx)];
                const float wi = twiddle_sin_[static_cast<std::size_t>(tw_idx)];
                const std::size_t u = static_cast<std::size_t>(start + k);
                const std::size_t v = static_cast<std::size_t>(start + k + half);
                const float tr = wr * real[v] - wi * imag[v];
                const float ti = wr * imag[v] + wi * real[v];
                real[v] = real[u] - tr;
                imag[v] = imag[u] - ti;
                real[u] += tr;
                imag[u] += ti;
            }
        }
    }
}

std::size_t FbankExtractor::num_frames(std::size_t num_samples) const noexcept {
    if (num_samples == 0) {
        return 0;
    }
    if (!config_.snip_edges) {
        return (num_samples + static_cast<std::size_t>(frame_shift_) / 2u) /
               static_cast<std::size_t>(frame_shift_);
    }
    if (num_samples < static_cast<std::size_t>(frame_length_)) {
        return 0;
    }
    return 1 + (num_samples - static_cast<std::size_t>(frame_length_)) / static_cast<std::size_t>(frame_shift_);
}

void FbankExtractor::compute_frame_with_scratch(
    const float* frame_samples,
    float* out_mel,
    FrameScratch& scratch) const {
    scratch.ensure_size(frame_length_, fft_size_);

    float mean = 0.0f;
    if (config_.remove_dc_offset) {
        double sum = 0.0;
        for (int i = 0; i < frame_length_; ++i) {
            sum += static_cast<double>(frame_samples[i]);
        }
        mean = static_cast<float>(sum / static_cast<double>(frame_length_));
    }

    // Copy + DC removal into caller/thread-local scratch buffer.
    for (int i = 0; i < frame_length_; ++i) {
        scratch.windowed[static_cast<std::size_t>(i)] = frame_samples[i] - mean;
    }

    // Pre-emphasis (in-place from back to front).
    if (config_.preemph > 0.0f) {
        for (int i = frame_length_ - 1; i > 0; --i) {
            scratch.windowed[static_cast<std::size_t>(i)] -=
                config_.preemph * scratch.windowed[static_cast<std::size_t>(i - 1)];
        }
        scratch.windowed[0] -= config_.preemph * scratch.windowed[0];
    }

    // Windowing + zero-pad to fft_size_.
    for (int i = 0; i < frame_length_; ++i) {
        scratch.real[static_cast<std::size_t>(i)] =
            scratch.windowed[static_cast<std::size_t>(i)] * window_[static_cast<std::size_t>(i)];
    }
    std::fill(scratch.real.begin() + frame_length_,
              scratch.real.begin() + fft_size_,
              0.0f);
    std::fill(scratch.imag.begin(),
              scratch.imag.begin() + fft_size_,
              0.0f);

    fft_radix2(scratch.real, scratch.imag);

    const int num_fft_bins = fft_size_ / 2 + 1;
    for (int k = 0; k < num_fft_bins; ++k) {
        const float re = scratch.real[static_cast<std::size_t>(k)];
        const float im = scratch.imag[static_cast<std::size_t>(k)];
        scratch.power[static_cast<std::size_t>(k)] = re * re + im * im;
    }

    for (int bin = 0; bin < config_.n_mels; ++bin) {
        const SparseMelFilter& f = mel_filters_[static_cast<std::size_t>(bin)];
        float energy = 0.0f;
        for (std::size_t j = 0; j < f.weights.size(); ++j) {
            energy += f.weights[j] * scratch.power[static_cast<std::size_t>(f.offset) + j];
        }
        out_mel[bin] = std::log(std::max(energy, config_.eps));
    }
}

void FbankExtractor::compute_frame(const float* frame_samples, float* out_mel) const {
    thread_local FrameScratch scratch;
    compute_frame_with_scratch(frame_samples, out_mel, scratch);
}

std::vector<float> FbankExtractor::compute_features(const float* samples, std::size_t num_samples) const {
    const std::size_t frames = num_frames(num_samples);
    if (!samples || frames == 0) {
        return {};
    }
    std::vector<float> out(frames * static_cast<std::size_t>(config_.n_mels));
    FrameScratch scratch;
    scratch.ensure_size(frame_length_, fft_size_);
    if (config_.snip_edges) {
        for (std::size_t f = 0; f < frames; ++f) {
            const float* frame_ptr = samples + f * static_cast<std::size_t>(frame_shift_);
            float* dst = out.data() + f * static_cast<std::size_t>(config_.n_mels);
            compute_frame_with_scratch(frame_ptr, dst, scratch);
        }
    } else {
        const std::ptrdiff_t pad_left =
            static_cast<std::ptrdiff_t>((frame_length_ - frame_shift_) / 2);
        std::vector<float> frame_buf(static_cast<std::size_t>(frame_length_));
        for (std::size_t f = 0; f < frames; ++f) {
            const std::ptrdiff_t start = static_cast<std::ptrdiff_t>(f * static_cast<std::size_t>(frame_shift_)) - pad_left;
            if (start >= 0 && static_cast<std::size_t>(start + frame_length_) <= num_samples) {
                compute_frame_with_scratch(samples + start, out.data() + f * static_cast<std::size_t>(config_.n_mels), scratch);
            } else {
                for (int i = 0; i < frame_length_; ++i) {
                    frame_buf[static_cast<std::size_t>(i)] = samples[reflect_index(start + i, num_samples)];
                }
                compute_frame_with_scratch(frame_buf.data(), out.data() + f * static_cast<std::size_t>(config_.n_mels), scratch);
            }
        }
    }
    return out;
}

StreamingFbank::StreamingFbank(const FrontendConfig& config)
    : extractor_(config),
      frame_scratch_(static_cast<std::size_t>(extractor_.frame_length_samples()), 0.0f) {}

std::size_t StreamingFbank::pad_left() const noexcept {
    if (extractor_.config().snip_edges) {
        return 0;
    }
    const int diff = extractor_.frame_length_samples() - extractor_.frame_shift_samples();
    return diff > 0 ? static_cast<std::size_t>(diff / 2) : 0;
}

void StreamingFbank::compact_buffer() {
    if (buffer_.empty()) {
        return;
    }
    const std::size_t shift = static_cast<std::size_t>(extractor_.frame_shift_samples());
    const std::size_t frame_len = static_cast<std::size_t>(extractor_.frame_length_samples());
    const std::size_t pl = pad_left();
    const std::size_t total = base_sample_idx_ + buffer_.size();

    const std::size_t next_raw_start = next_frame_ * shift;
    std::size_t keep_from = (next_raw_start > pl) ? (next_raw_start - pl) : 0;
    // When snip_edges=false, retain the trailing frame_len samples so end-of-stream
    // reflection in flush_frames() always has its mirrored indices in buffer_.
    if (!extractor_.config().snip_edges && total > frame_len) {
        keep_from = std::min(keep_from, total - frame_len);
    } else if (!extractor_.config().snip_edges) {
        keep_from = 0;
    }
    if (keep_from > base_sample_idx_ + 4096) {
        const std::size_t drop = keep_from - base_sample_idx_;
        buffer_.erase(buffer_.begin(), buffer_.begin() + static_cast<std::ptrdiff_t>(drop));
        base_sample_idx_ = keep_from;
    }
}

void StreamingFbank::accept_waveform(const float* samples, std::size_t num_samples) {
    if (!samples || num_samples == 0) {
        return;
    }
    compact_buffer();
    buffer_.insert(buffer_.end(), samples, samples + num_samples);
}

std::size_t StreamingFbank::num_frames_ready() const noexcept {
    const std::size_t total = base_sample_idx_ + buffer_.size();
    if (total == 0) {
        return 0;
    }
    const std::size_t shift = static_cast<std::size_t>(extractor_.frame_shift_samples());
    const std::size_t frame_len = static_cast<std::size_t>(extractor_.frame_length_samples());
    if (finished_) {
        const std::size_t max_frames = extractor_.num_frames(total);
        return max_frames > next_frame_ ? (max_frames - next_frame_) : 0;
    }
    if (extractor_.config().snip_edges) {
        const std::size_t max_frames = extractor_.num_frames(total);
        return max_frames > next_frame_ ? (max_frames - next_frame_) : 0;
    }
    // snip_edges=false: a frame is ready before flush once its right edge does not
    // require right-edge reflection (and left-edge reflection indices are available).
    const std::size_t pl = pad_left();
    const std::size_t right_extent = frame_len - pl;
    if (total < right_extent || total < pl) {
        return 0;
    }
    const std::size_t max_frames = 1 + (total - right_extent) / shift;
    return max_frames > next_frame_ ? (max_frames - next_frame_) : 0;
}

std::size_t StreamingFbank::drain_frames(std::vector<float>& out, std::size_t max_frames) {
    const std::size_t ready = num_frames_ready();
    if (ready == 0) {
        return 0;
    }
    const std::size_t n_frames = (max_frames == 0) ? ready : std::min(ready, max_frames);
    const std::size_t n_mels = static_cast<std::size_t>(extractor_.n_mels());
    const std::size_t shift = static_cast<std::size_t>(extractor_.frame_shift_samples());
    const std::size_t frame_len = static_cast<std::size_t>(extractor_.frame_length_samples());
    const std::ptrdiff_t pl = static_cast<std::ptrdiff_t>(pad_left());
    const std::size_t total = base_sample_idx_ + buffer_.size();
    const std::size_t base = out.size();
    out.resize(base + n_frames * n_mels);

    for (std::size_t i = 0; i < n_frames; ++i) {
        const std::size_t f = next_frame_ + i;
        const std::ptrdiff_t start = static_cast<std::ptrdiff_t>(f * shift) - pl;
        float* dst = out.data() + base + i * n_mels;
        if (start >= static_cast<std::ptrdiff_t>(base_sample_idx_) &&
            static_cast<std::size_t>(start) + frame_len <= total) {
            const float* frame_ptr = buffer_.data() + (static_cast<std::size_t>(start) - base_sample_idx_);
            extractor_.compute_frame(frame_ptr, dst);
        } else {
            for (std::size_t j = 0; j < frame_len; ++j) {
                const std::size_t g_idx = reflect_index(start + static_cast<std::ptrdiff_t>(j), total);
                frame_scratch_[j] = buffer_[g_idx - base_sample_idx_];
            }
            extractor_.compute_frame(frame_scratch_.data(), dst);
        }
    }
    next_frame_ += n_frames;
    return n_frames;
}

std::size_t StreamingFbank::flush_frames(std::vector<float>& out) {
    finished_ = true;
    return drain_frames(out, 0);
}

void StreamingFbank::reset() noexcept {
    buffer_.clear();
    base_sample_idx_ = 0;
    next_frame_ = 0;
    finished_ = false;
}

std::vector<VadSegment> detect_speech_segments(
    const float* samples,
    std::size_t num_samples,
    int sample_rate,
    const VadConfig& config) {
    std::vector<VadSegment> segments;
    if (!samples || num_samples == 0 || sample_rate <= 0) {
        return segments;
    }

    const std::size_t frame_len = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(static_cast<double>(sample_rate) * config.frame_ms * 0.001)));
    const std::size_t hop_len = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(static_cast<double>(sample_rate) * config.hop_ms * 0.001)));
    if (num_samples < frame_len) {
        return segments;
    }

    const std::size_t n_frames = 1 + (num_samples - frame_len) / hop_len;
    std::vector<float> frame_db(n_frames);
    for (std::size_t f = 0; f < n_frames; ++f) {
        const float* p = samples + f * hop_len;
        double sum_sq = 0.0;
        for (std::size_t i = 0; i < frame_len; ++i) {
            const double v = static_cast<double>(p[i]);
            sum_sq += v * v;
        }
        const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(frame_len)));
        frame_db[f] = rms_to_db(rms);
    }

    // Estimate noise floor from 15th percentile of frame energy.
    std::vector<float> sorted_db = frame_db;
    const std::size_t pct_idx = static_cast<std::size_t>(0.15 * static_cast<double>(sorted_db.size()));
    std::nth_element(sorted_db.begin(), sorted_db.begin() + static_cast<std::ptrdiff_t>(pct_idx), sorted_db.end());
    const float noise_floor_db = sorted_db[pct_idx];
    const float threshold_db = std::max(config.energy_threshold_db, noise_floor_db + config.noise_floor_margin_db);

    const std::size_t min_speech_frames = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::ceil(static_cast<double>(config.min_speech_ms) / config.hop_ms)));
    const std::size_t min_silence_frames = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::ceil(static_cast<double>(config.min_silence_ms) / config.hop_ms)));
    const std::size_t pad_samples =
        static_cast<std::size_t>(std::llround(static_cast<double>(sample_rate) * config.padding_ms * 0.001));

    bool in_speech = false;
    std::size_t seg_start = 0;
    std::size_t seg_last_active = 0;
    std::size_t silence_run = 0;

    auto finalize_segment = [&](std::size_t f_start, std::size_t f_end_inclusive) {
        if (f_end_inclusive + 1 < f_start + min_speech_frames) {
            return;
        }
        double sum_db = 0.0;
        float peak_db = -100.0f;
        for (std::size_t k = f_start; k <= f_end_inclusive; ++k) {
            sum_db += static_cast<double>(frame_db[k]);
            peak_db = std::max(peak_db, frame_db[k]);
        }
        const float mean_db = static_cast<float>(sum_db / static_cast<double>(f_end_inclusive - f_start + 1));

        const std::size_t raw_start = f_start * hop_len;
        const std::size_t raw_end = std::min(num_samples, f_end_inclusive * hop_len + frame_len);
        const std::size_t padded_start = (raw_start > pad_samples) ? (raw_start - pad_samples) : 0;
        const std::size_t padded_end = std::min(num_samples, raw_end + pad_samples);

        if (!segments.empty() && padded_start <= segments.back().end_sample) {
            segments.back().end_sample = std::max(segments.back().end_sample, padded_end);
            segments.back().peak_db = std::max(segments.back().peak_db, peak_db);
            segments.back().mean_db = 0.5f * (segments.back().mean_db + mean_db);
        } else {
            segments.push_back(VadSegment{padded_start, padded_end, mean_db, peak_db});
        }
    };

    for (std::size_t f = 0; f < n_frames; ++f) {
        const bool active = frame_db[f] >= threshold_db;
        if (active) {
            if (!in_speech) {
                in_speech = true;
                seg_start = f;
            }
            seg_last_active = f;
            silence_run = 0;
        } else if (in_speech) {
            ++silence_run;
            if (silence_run >= min_silence_frames) {
                finalize_segment(seg_start, seg_last_active);
                in_speech = false;
                silence_run = 0;
            }
        }
    }

    if (in_speech) {
        finalize_segment(seg_start, seg_last_active);
    }

    return segments;
}

}  // namespace strix::tinyasr
