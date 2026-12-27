#pragma once

#include "openfhe.h"
#include <stdexcept>
#include <vector>

namespace confhe {
using namespace lbcrypto;

inline void RequireSingleTower(const Ciphertext<DCRTPoly>& value) {
    if (value->GetElements().size() != 2 || value->GetElements()[0].GetNumOfElements() != 1 ||
        value->GetElements()[1].GetNumOfElements() != 1) {
        throw std::runtime_error("Expected a two-component ciphertext with exactly one tower");
    }
}

inline Ciphertext<DCRTPoly> ShiftMonomial(const Ciphertext<DCRTPoly>& value, std::size_t shift) {
    RequireSingleTower(value);
    auto output = value->Clone();
    for (auto& element : output->GetElements()) {
        element.SetFormat(Format::COEFFICIENT);
        auto& poly = element.GetAllElements()[0];
        auto coeffs = poly.GetValues();
        const auto& modulus = poly.GetModulus();
        const std::size_t n = coeffs.GetLength();
        if (shift >= n) throw std::invalid_argument("Monomial shift exceeds the ring degree");
        for (std::size_t index = 0; index < n; ++index) {
            const auto moved = index + shift;
            const auto& coefficient = poly.GetValues()[index];
            coeffs[moved % n] = moved < n ? coefficient : NativeInteger(0).ModSub(coefficient, modulus);
        }
        poly.SetValues(std::move(coeffs), Format::COEFFICIENT);
        element.SetFormat(Format::EVALUATION);
    }
    return output;
}

struct MaskedCiphertext {
    Ciphertext<DCRTPoly> wire;
    std::vector<NativeInteger> server_share;
};

inline MaskedCiphertext MakeServerShare(const Ciphertext<DCRTPoly>& value, std::size_t lanes) {
    RequireSingleTower(value);
    auto wire = value->Clone();
    auto& constant = wire->GetElements()[0];
    DCRTPoly::DugType generator;
    DCRTPoly mask(generator, constant.GetParams(), Format::COEFFICIENT);
    const auto& coefficients = mask.GetAllElements()[0].GetValues();
    if (lanes > coefficients.GetLength()) throw std::invalid_argument("Too many coefficient lanes");
    std::vector<NativeInteger> share;
    share.reserve(lanes);
    for (std::size_t lane = 0; lane < lanes; ++lane) share.push_back(coefficients[lane]);
    mask.SetFormat(constant.GetFormat());
    constant -= mask;
    return {std::move(wire), std::move(share)};
}

inline std::vector<NativeInteger> ReadClientShare(
        const PrivateKey<DCRTPoly>& key, const Ciphertext<DCRTPoly>& wire, std::size_t lanes) {
    RequireSingleTower(wire);
    auto secret = key->GetPrivateElement();
    secret.DropLastElements(secret.GetNumOfElements() - 1);
    const auto& elements = wire->GetElements();
    auto constant = elements[0];
    auto linear = elements[1];
    constant.SetFormat(Format::EVALUATION);
    linear.SetFormat(Format::EVALUATION);
    secret.SetFormat(Format::EVALUATION);
    if (secret.GetParams()->GetModulus() != constant.GetParams()->GetModulus())
        throw std::runtime_error("Secret key and masked ciphertext towers differ");
    auto phase = constant + linear * secret;
    phase.SetFormat(Format::COEFFICIENT);
    const auto& coefficients = phase.GetAllElements()[0].GetValues();
    if (lanes > coefficients.GetLength()) throw std::invalid_argument("Too many coefficient lanes");
    std::vector<NativeInteger> share;
    share.reserve(lanes);
    for (std::size_t lane = 0; lane < lanes; ++lane) share.push_back(coefficients[lane]);
    return share;
}

}  // namespace confhe
