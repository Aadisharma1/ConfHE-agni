#pragma once
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace confhe {
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Only the party's own residue crosses the interface to the garbled circuit.
class Session {
  public:
    Session(bool server, unsigned port);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    void send(const std::string& body);
    std::string receive();
    bool nonnegative(uint64_t share, uint64_t q, bool calibration);
    uint64_t sent() const;
    uint64_t received() const;
    const bool server;
  private:
    struct Channel;
    Channel* io;
};
}  // namespace confhe
