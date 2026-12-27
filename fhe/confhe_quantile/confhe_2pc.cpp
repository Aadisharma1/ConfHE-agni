#include "channel.h"
#include <emp-sh2pc/emp-sh2pc.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#include <stdexcept>
#include <thread>

namespace confhe {
// NetIO's default listener binds all interfaces. Keep this experiment loopback-only.
struct Session::Channel : emp::IOChannel<Channel> {
    int fd;
    uint64_t incoming = 0;

    Channel(bool server, unsigned port) {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);
        auto* addr = reinterpret_cast<sockaddr*>(&address);
        fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) throw std::runtime_error("socket failed");
        int one = 1;
        if (server) {
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            if (bind(fd, addr, sizeof(address)) || listen(fd, 1))
                throw std::runtime_error("loopback bind/listen failed");
            int accepted = accept(fd, nullptr, nullptr);
            close(fd);
            if (accepted < 0) throw std::runtime_error("accept failed");
            fd = accepted;
        } else {
            for (int i = 0; connect(fd, addr, sizeof(address)); ++i) {
                if (errno != ECONNREFUSED || i >= 200) throw std::runtime_error("connect failed");
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        }
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    }
    ~Channel() { close(fd); }
    void flush() {}  // No userspace buffer.
    void send_data_internal(const void* data, size_t n) {
        auto ptr = static_cast<const char*>(data);
        while (n) {
            auto k = ::send(fd, ptr, n, MSG_NOSIGNAL);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) throw std::runtime_error("socket write failed");
            ptr += k;
            n -= k;
        }
    }
    void recv_data_internal(void* data, size_t n) {
        auto ptr = static_cast<char*>(data);
        while (n) {
            auto k = ::recv(fd, ptr, n, 0);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) throw std::runtime_error("socket read failed");
            incoming += k;
            ptr += k;
            n -= k;
        }
    }
};

Session::Session(bool is_server, unsigned port) : server(is_server), io(new Channel(server, port)) {
    emp::setup_semi_honest(io, server ? emp::ALICE : emp::BOB);
}
Session::~Session() {
    emp::finalize_semi_honest();
    delete io;
}
uint64_t Session::sent() const { return io->counter; }
uint64_t Session::received() const { return io->incoming; }
void Session::send(const std::string& body) {
    const uint64_t length = body.size();  // Both peers run on the same host.
    io->send_data(&length, sizeof(length));
    io->send_data(body.data(), length);
}
std::string Session::receive() {
    uint64_t length;
    io->recv_data(&length, sizeof(length));
    if (!length || length > (4ULL << 30)) throw std::runtime_error("invalid frame size");
    std::string body(length, '\0');
    io->recv_data(body.data(), length);
    return body;
}

bool Session::nonnegative(uint64_t share, uint64_t q, bool calibration) {
    if (q < (1ULL << 59) || q >= (1ULL << 60) || !(q & 1) || share >= q)
        throw std::invalid_argument("invalid 60-bit residue or modulus");
    // Zero extension allows a carry bit and a separate sign bit for EMP's signed geq.
    emp::Integer a(60, server ? share : 0, emp::ALICE);
    emp::Integer b(60, server ? 0 : share, emp::BOB);
    a.resize(62, false);
    b.resize(62, false);
    const emp::Integer modulus(62, q, emp::PUBLIC);
    const emp::Integer half(62, q / 2, emp::PUBLIC);
    const auto sum = a + b;
    const auto residue = sum.select(sum.geq(modulus), sum - modulus);
    const auto included = half.geq(residue);
    // Only the controller's branch bit is public. Membership goes to Bob alone.
    return included.reveal<bool>(calibration ? emp::PUBLIC : emp::BOB);
}
}  // namespace confhe
