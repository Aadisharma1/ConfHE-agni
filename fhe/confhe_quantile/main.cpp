#include "channel.h"
#include "constant_slot_shares.h"
#include "minimax_stages.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <sys/resource.h>
#include <vector>

using namespace lbcrypto;
using Ct = Ciphertext<DCRTPoly>;
using confhe::Clock;
using confhe::elapsed;
using confhe::Session;
constexpr unsigned slots = 32768;
constexpr uint64_t fixture_q = 1152921504606584833ULL;

static long peak_kib() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
    return usage.ru_maxrss;
}

// This routine only serializes ciphertexts. Evaluation keys use the separate setup channel phase.
static size_t send_ct(Session& io, const Ct& ct) {
    std::ostringstream out;
    Serial::Serialize(ct, out, SerType::BINARY);
    if (!out) throw std::runtime_error("ciphertext serialization failed");
    const auto length = out.tellp();
    io.send(out.str());
    return static_cast<size_t>(length);
}
static Ct recv_ct(Session& io) {
    std::istringstream in(io.receive());
    Ct ct;
    Serial::Deserialize(ct, in, SerType::BINARY);
    if (!in || !ct) throw std::runtime_error("ciphertext deserialization failed");
    return ct;
}

static void exchange_keys(Session& io, const PrivateKey<DCRTPoly>& secret) {
    using Context = CryptoContextImpl<DCRTPoly>;
    for (bool mult : {true, false}) {
        if (io.server) {
            std::istringstream in(io.receive());
            bool ok = mult ? Context::DeserializeEvalMultKey(in, SerType::BINARY)
                           : Context::DeserializeEvalAutomorphismKey(in, SerType::BINARY);
            if (!ok || !in) throw std::runtime_error("missing evaluation keys");
        } else {
            std::ostringstream out;
            const auto& tag = secret->GetKeyTag();
            bool ok = mult ? Context::SerializeEvalMultKey(out, SerType::BINARY, tag)
                           : Context::SerializeEvalAutomorphismKey(out, SerType::BINARY, tag);
            if (!ok || !out) throw std::runtime_error("evaluation key serialization failed");
            io.send(out.str());
        }
    }
}

// Send only the ring-masked ciphertext. The other share never leaves Alice in plaintext.
struct Comparison {
    uint64_t masked_bytes = 0, emp_sent = 0, emp_received = 0, q = 0;
    unsigned rounds = 0, comparisons = 0;
    double emp_ms = 0;
    std::string bits;

    bool compare(Session& io, const PrivateKey<DCRTPoly>& secret, Ct ct, unsigned lanes, bool calibration) {
        std::vector<NativeInteger> shares;
        if (io.server) {
            auto masked = confhe::MakeServerShare(ct, lanes);
            masked_bytes += send_ct(io, masked.wire);
            shares = std::move(masked.server_share);
        } else {
            const auto before = io.received();
            ct = recv_ct(io);
            masked_bytes += io.received() - before - sizeof(uint64_t);
            shares = confhe::ReadClientShare(secret, ct, lanes);
        }
        q = ct->GetElements()[0].GetElementAtIndex(0).GetModulus().ConvertToInt();
        const auto start = Clock::now();
        const auto up = io.sent(), down = io.received();
        bool bit = false;
        for (auto& value : shares) {
            bit = io.nonnegative(value.ConvertToInt(), q, calibration);
            if (calibration || !io.server) bits.push_back(bit ? '1' : '0');
            ++comparisons;
        }
        emp_ms += elapsed(start);
        emp_sent += io.sent() - up;
        emp_received += io.received() - down;
        ++rounds;
        return bit;
    }
};

// Public, deterministic edge vectors are confined to the test path.
static void check_edges(Session& io) {
    constexpr uint64_t q = fixture_q, half = q / 2;
    for (uint64_t value : std::vector<uint64_t>{0, 1, half - 1, half, half + 1, half + 2, q - 1})
        for (uint64_t mask : std::vector<uint64_t>{0, 1, half, half + 1, q - 1})
            for (bool public_bit : {true, false}) {
                auto own = io.server ? mask : (value + q - mask) % q;
                const bool bit = io.nonnegative(own, q, public_bit);
                if ((!io.server || public_bit) && bit != (value <= half))
                    throw std::runtime_error("EMP sign boundary failed");
            }
}

int run(int argc, char** argv, bool quantile) {
    try {
        if (argc < 4 || (std::string(argv[1]) != "server" && std::string(argv[1]) != "client"))
            throw std::invalid_argument("server|client PORT --smoke-test | N C ITERS [Q_HI]");
        const bool server = std::string(argv[1]) == "server";
        const unsigned port = std::stoul(argv[2]);
        const bool smoke = std::string(argv[3]) == "--smoke-test";
        if (port == 0 || port > 65535 || argc != (smoke ? 4 : (quantile ? 6 : 7)))
            throw std::invalid_argument("invalid arguments");
        const unsigned n = smoke ? 1024 : std::stoul(argv[3]);
        const unsigned classes = smoke ? 2 : std::stoul(argv[4]);
        const unsigned iterations = smoke ? 0 : std::stoul(argv[5]);
        const double upper = (smoke || quantile) ? 1. : std::stod(argv[6]);
        if ((n != 1024 && n != 4096) || (classes != 2 && classes != 7 && classes != 9) ||
            (!smoke && !iterations) || !std::isfinite(upper) || std::abs(upper) > 1)
            throw std::invalid_argument("invalid benchmark case");
        std::cout << std::setprecision(17);
        const auto setup = Clock::now();
        Session io(server, port);
        const auto emp_setup_sent = io.sent(), emp_setup_received = io.received();
        CCParams<CryptoContextCKKSRNS> parameters;
        parameters.SetSecurityLevel(HEStd_128_classic);
        parameters.SetScalingModSize(40);
        parameters.SetFirstModSize(60);
        if (smoke) {
            parameters.SetScalingTechnique(FIXEDAUTO);
            parameters.SetMultiplicativeDepth(1);
        } else {
            parameters.SetRingDim(65536);
            parameters.SetMultiplicativeDepth(27);
            parameters.SetBatchSize(slots);
        }
        auto cc = GenCryptoContext(parameters);
        for (auto feature : {PKE, KEYSWITCH, LEVELEDSHE, ADVANCEDSHE}) cc->Enable(feature);
        std::vector<int32_t> rotations;
        for (unsigned shift = 1; shift < slots; shift *= 2) rotations.push_back(shift);
        KeyPair<DCRTPoly> keys;
        if (!server) {
            keys = cc->KeyGen();
            cc->EvalMultKeyGen(keys.secretKey);
            cc->EvalRotateKeyGen(keys.secretKey, smoke ? std::vector<int32_t>{1} : rotations);
        }
        exchange_keys(io, keys.secretKey);
        // Synchronize before separating setup from query traffic and timing.
        if (server) io.send("ready");
        else if (io.receive() != "ready") throw std::runtime_error("setup sync failed");
        std::cout << "{\"phase\":\"setup\",\"sent\":" << io.sent() << ",\"received\":" << io.received()
                  << ",\"emp_sent\":" << emp_setup_sent << ",\"emp_received\":" << emp_setup_received
                  << ",\"eval_key_bytes\":" << ((server ? io.received()-emp_setup_received
                                                       : io.sent()-emp_setup_sent) - 16)
                  << ",\"ms\":" << elapsed(setup) << ",\"peak_kib\":" << peak_kib()
                  << ",\"ring_dimension\":" << cc->GetRingDimension() << "}" << std::endl;
        const auto indicator = [&](Ct ct, bool calibration) {
            const auto evaluate = [&](const std::array<double, 4>& stage, bool last) {
                const double scale = last ? 2 * kMinimaxScale : kMinimaxScale;
                std::vector<double> poly{last ? .5 : 0., stage[0]/scale, 0., stage[1]/scale,
                                         0., stage[2]/scale, 0., stage[3]/scale};
                while (poly.back() == 0.) poly.pop_back();
                ct = cc->EvalPoly(ct, poly);
            };
            if (calibration) evaluate(kMinimaxStages.front(), false);
            for (std::size_t index = 0; index < kMinimaxStages.size(); ++index)
                evaluate(kMinimaxStages[index], index + 1 == kMinimaxStages.size());
            return ct;
        };
        const auto packed = [&](const std::vector<double>& values, const Ct& at) {
            return cc->MakeCKKSPackedPlaintext(values, 1, at->GetLevel(), nullptr, slots);
        };
        const auto bottom = [&](Ct ct) {
            auto scheme = cc->GetScheme();
            if (ct->GetNoiseScaleDeg() > 1) scheme->ModReduceInternalInPlace(ct, ct->GetNoiseScaleDeg() - 1);
            const auto towers = ct->GetElements()[0].GetNumOfElements();
            if (towers > 1) scheme->LevelReduceInternalInPlace(ct, towers - 1);
            confhe::RequireSingleTower(ct);
            return ct;
        };
        const auto sum_slots = [&](Ct ct) {
            for (auto shift : rotations) ct = cc->EvalAdd(ct, cc->EvalRotate(ct, shift));
            return ct;
        };

        if (smoke) {
            check_edges(io);
            Ct ct;
            const unsigned count = cc->GetRingDimension()/2;
            if (!server) {
                for (double v : {0.25, -0.375})
                    send_ct(io, cc->Encrypt(keys.publicKey, cc->MakeCKKSPackedPlaintext(std::vector<double>(count, v))));
            } else {
                auto first = bottom(cc->EvalRotate(recv_ct(io), 1));
                auto second = bottom(recv_ct(io));
                ct = cc->EvalAdd(first, confhe::ShiftMonomial(second, 1));
            }
            Comparison check;
            check.compare(io, keys.secretKey, ct, 2, quantile);
            if ((!server || quantile) && check.bits != "10") throw std::runtime_error("masked CKKS smoke failed");
            std::cout << "{\"phase\":\"smoke\",\"edge_checks\":70,\"ckks_checks\":2,\"bits\":\""
                      << check.bits << "\",\"sent\":" << io.sent() << ",\"received\":" << io.received() << "}" << std::endl;
            return 0;
        }

        for (unsigned iteration = 0; iteration <= iterations; ++iteration) {
            const auto start = Clock::now();
            const uint64_t before_tx = io.sent(), before_rx = io.received();
            double he_ms = 0;
            Comparison result;
            const auto transfer = [&](const std::vector<double>& values) -> Ct {
                if (server) return recv_ct(io);
                send_ct(io, cc->Encrypt(keys.publicKey, cc->MakeCKKSPackedPlaintext(values)));
                return nullptr;
            };
            if (quantile) {
                Ct calibration;
                for (unsigned h = 0; h < 3; ++h) {
                    std::vector<double> part;
                    if (!server) {
                        part.resize(slots);
                        for (unsigned tile = 0; tile < slots; tile += n)
                            for (unsigned i = h*n/3; i < (h+1)*n/3; ++i)
                                part[tile + i] = 1.8 * ((i*37U) % 1009U) / 1008.0 - .9;
                    }
                    auto ct = transfer(part);
                    if (server) calibration = calibration ? cc->EvalAdd(calibration, ct) : ct;
                }
                const double rank = std::ceil((n + 1) * .9) + n * 5e-7 + .05;
                double lo = -1., hi = 1.;
                for (unsigned round = 0; round < 12; ++round) {
                    const double mid = (lo + hi) / 2;
                    Ct total;
                    if (server) {
                        const auto begin = Clock::now();
                        auto estimate = indicator(cc->EvalMult(cc->EvalSub(mid, calibration), 1 / (1 + std::abs(mid))), true);
                        // Subtract the safe rank per slot before summing. Tiling preserves sign.
                        total = sum_slots(bottom(cc->EvalSub(estimate, rank/n)));
                        he_ms += elapsed(begin);
                    }
                    if (result.compare(io, keys.secretKey, total, 1, true)) hi = mid;
                    else lo = mid;
                }
            } else {
                unsigned width = 1;
                while (width < classes - 1) width *= 2;
                const double q_cal = std::min(1., upper + (1. + std::abs(upper)) * .0035 + .001);
                const double a1 = classes == 2 ? .000001 : (classes == 7 ? .00189 : .00213);
                const double q_online = (q_cal + a1) / (1. + (q_cal < -a1 ? a1 : -a1));
                if (q_online >= 1.) {
                    if (!server) result.bits.assign(classes, '1');
                } else {
                    std::vector<double> lanes;
                    if (!server) {
                        std::vector<double> logits(classes);
                        lanes.resize(slots);
                        for (unsigned y = 0; y < classes; ++y) logits[y] = (int(y * 17 % 101) - 50) / 100.;
                        // Exercise both outcomes before timing the original binary fixture.
                        if (classes == 2 && iteration == 0) logits = {-.45, .45};
                        for (unsigned y = 0; y < classes; ++y) {
                            unsigned index = 0;
                            for (unsigned j = 0; j < classes; ++j) if (j != y) {
                                const unsigned slot = 2 * (y * width + index++);
                                lanes[slot] = logits[j];
                                lanes[slot + 1] = logits[y];
                            }
                        }
                    }
                    const auto input = transfer(lanes);
                    Ct pack;
                    if (server) {
                        const auto begin = Clock::now();
                        const auto difference = cc->EvalSub(input, cc->EvalRotate(input, 1));
                        auto product = indicator(cc->EvalMult(cc->EvalSub(q_online, difference), 1 / (1 + std::abs(q_online))), false);
                        if (width != classes - 1) {
                            std::vector<double> active(slots, 1.), padding(slots, 0.);
                            for (unsigned y = 0; y < classes; ++y) for (unsigned j = classes - 1; j < width; ++j) {
                                active[2 * (y * width + j)] = 0.;
                                padding[2 * (y * width + j)] = 1.;
                            }
                            product = cc->EvalMult(product, packed(active, product));
                            auto padding_pt = packed(padding, product);
                            product = cc->EvalAdd(product, padding_pt);
                        }
                        for (unsigned step = 1; step < width; step *= 2)
                            product = cc->EvalMult(product, cc->EvalRotate(product, 2 * step));
                        product = cc->EvalSub(product, .5);
                        for (unsigned y = 0; y < classes; ++y) {
                            std::vector<double> mask(slots, 0.);
                            mask[2 * y * width] = 1.;
                            auto replicated = sum_slots(bottom(cc->EvalMult(product, packed(mask, product))));
                            auto shifted = confhe::ShiftMonomial(replicated, y);
                            pack = pack ? cc->EvalAdd(pack, shifted) : shifted;
                        }
                        he_ms += elapsed(begin);
                    }
                    result.compare(io, keys.secretKey, pack, classes, false);
                }
            }
            // Bob acknowledges receipt so the end-to-end timer includes evaluation of the last bit.
            if (!server) io.send("ok");
            else if (io.receive() != "ok") throw std::runtime_error("query sync failed");
            const auto ms = elapsed(start);
            if (result.rounds && result.q != fixture_q) throw std::runtime_error("unexpected q0");
            std::cout << "{\"phase\":\"query\",\"iteration\":" << iteration
                      << ",\"ms\":" << ms << ",\"he_ms\":" << he_ms
                      << ",\"emp_ms\":" << result.emp_ms << ",\"rounds\":" << result.rounds
                      << ",\"comparisons\":" << result.comparisons
                      << ",\"sent\":" << io.sent() - before_tx << ",\"received\":" << io.received() - before_rx
                      << ",\"emp_sent\":" << result.emp_sent << ",\"emp_received\":" << result.emp_received
                      << ",\"masked_ct_bytes\":" << result.masked_bytes << ",\"q0\":" << result.q
                      << ",\"peak_kib\":" << peak_kib() << ",\"bits\":\"" << result.bits << "\"}" << std::endl;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
