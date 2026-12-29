#pragma once
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#ifdef __linux__
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace strix::exec {
// Sequential packed RGB8 [T,H,W,3]. Pass by std::ref to a copying decoder.
// Call finish() to check buffered writes and the encoder's exit status.
class VideoWriter {
    using Path = std::filesystem::path;
    int width_, height_, next_ = 0;
    std::size_t stride_;
    Path directory_;
    std::ostream *raw_ = nullptr;
    bool closed_ = false;
#ifdef __linux__
    int socket_ = -1;
    pid_t child_ = -1;

    void launch(const Path &exe, const Path &output, int fps) {
        if (!exe.is_absolute() || exe.string().find('\0') != std::string::npos ||
            output.filename().empty() || output.string().find('\0') != std::string::npos ||
            fps <= 0 || width_ % 2 || height_ % 2)
            throw std::invalid_argument("MP4 requires absolute executable, output, positive fps and even dimensions");
        std::vector<std::string> args{
            exe.string(), "-nostdin", "-loglevel", "error", "-n", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", std::to_string(width_) + "x" + std::to_string(height_),
            "-framerate", std::to_string(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-f", "mp4", std::filesystem::absolute(output).string()};
        std::vector<char *> argv;
        for (auto &arg : args)
            argv.push_back(arg.data());
        argv.push_back(nullptr);

        // A socket pair allows MSG_NOSIGNAL without changing process signal handlers.
        int ends[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, ends))
            throw std::system_error(errno, std::generic_category(), "video pipe");
        posix_spawn_file_actions_t actions;
        int error = posix_spawn_file_actions_init(&actions);
        if (!error) {
            error = posix_spawn_file_actions_adddup2(&actions, ends[1], STDIN_FILENO);
            if (!error)
                error = posix_spawn(&child_, exe.c_str(), &actions, nullptr, argv.data(), environ);
            posix_spawn_file_actions_destroy(&actions);
        }
        ::close(ends[1]);
        if (error) {
            ::close(ends[0]);
            throw std::system_error(error, std::generic_category(), "launch encoder");
        }
        socket_ = ends[0];
    }

    bool reap() noexcept {
        if (socket_ < 0)
            return true;
        ::close(socket_);
        socket_ = -1;
        int status = 0;
        pid_t result;
        do {
            result = ::waitpid(child_, &status, 0);
        } while (result < 0 && errno == EINTR);
        return result == child_ && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
#endif
    VideoWriter(int width, int height) : width_(width), height_(height) {
        if (width <= 0 || height <= 0 || std::size_t(width) > SIZE_MAX / 3 / std::size_t(height))
            throw std::invalid_argument("invalid RGB dimensions");
        stride_ = std::size_t(width) * std::size_t(height) * 3;
        if (stride_ > std::size_t(std::numeric_limits<std::streamsize>::max()))
            throw std::invalid_argument("RGB frame too large");
    }

    void frame(int index, const char *data) {
#ifdef __linux__
        if (socket_ >= 0) {
            for (std::size_t left = stride_; left;) {
                const auto n = ::send(socket_, data, left, MSG_NOSIGNAL);
                if (n < 0 && errno == EINTR)
                    continue;
                if (n <= 0)
                    throw std::system_error(n ? errno : EPIPE, std::generic_category(), "encoder write");
                data += n;
                left -= std::size_t(n);
            }
            return;
        }
#endif
        const auto bytes = static_cast<std::streamsize>(stride_);
        if (raw_) {
            if (!raw_->write(data, bytes))
                throw std::runtime_error("raw RGB write failed");
            return;
        }
        auto number = std::to_string(index);
        if (number.size() < 6)
            number.insert(0, 6 - number.size(), '0');
        std::ofstream out(directory_ / ("frame_" + number + ".ppm"), std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << "P6\n" + std::to_string(width_) + " " + std::to_string(height_) + "\n255\n";
        out.write(data, bytes);
        out.close();
    }

  public:
    VideoWriter(const VideoWriter &) = delete;
    VideoWriter &operator=(const VideoWriter &) = delete;

    // PPM sequence starting at frame_000000.ppm. Matching files are replaced.
    VideoWriter(int width, int height, const Path &directory) : VideoWriter(width, height) {
        directory_ = std::filesystem::absolute(directory);
        std::filesystem::create_directories(directory_);
    }
    // Caller owns the binary stream and keeps it alive through finish().
    VideoWriter(int width, int height, std::ostream &raw) : VideoWriter(width, height) { raw_ = &raw; }
#ifdef __linux__
    // Trusted absolute FFmpeg executable with libx264. No shell, no overwrite.
    VideoWriter(int width, int height, const Path &exe, const Path &output, int fps)
        : VideoWriter(width, height) {
        launch(exe, output, fps);
    }
#endif
    ~VideoWriter() {
#ifdef __linux__
        reap();
#endif
    }
    void operator()(int first, int count, std::span<const std::uint8_t> rgb) {
        if (closed_ || first != next_ || count <= 0 || count > std::numeric_limits<int>::max() - next_ ||
            rgb.size() % stride_ || rgb.size() / stride_ != std::size_t(count))
            throw std::invalid_argument("invalid RGB frame sequence");
        closed_ = true; // A partial write cannot be retried safely.
        for (int i = 0; i < count; ++i) {
            frame(next_, reinterpret_cast<const char *>(rgb.data()));
            ++next_;
            rgb = rgb.subspan(stride_);
        }
        closed_ = false;
    }
    void finish() {
        if (closed_)
            throw std::logic_error("video writer closed or failed");
        closed_ = true;
#ifdef __linux__
        if (!reap())
            throw std::runtime_error("MP4 encoder failed");
#endif
        if (raw_ && !raw_->flush())
            throw std::runtime_error("raw RGB flush failed");
        if (!next_)
            throw std::runtime_error("empty video");
    }
};
} // namespace strix::exec
