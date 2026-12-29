// Trusted-owner measurement harness. Only aggregate diagnostics leave the local runner.
// Decryption probes are excluded from timed measurements. Never expose this as a service.
#include "../confhe_quantile/minimax_stages.h"
#include "openfhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <sys/resource.h>

using namespace lbcrypto;
using CT = Ciphertext<DCRTPoly>;
using Vec = std::vector<double>;
using Clock = std::chrono::steady_clock;
constexpr unsigned slots = 32768;

static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
static long rss() {
    rusage r{};
    if (getrusage(RUSAGE_SELF, &r)) throw std::runtime_error("getrusage failed");
    return r.ru_maxrss * 1024L;
}
static void check(bool ok) {
    if (!ok) throw std::runtime_error("invalid v5 request or nonfinite result");
}
static double number() {
    double x;
    check(bool(std::cin >> x) && std::isfinite(x));
    return x;
}
static size_t bytes(const CT& ct) {
    std::ostringstream data;
    Serial::Serialize(ct, data, SerType::BINARY);
    check(data.good());
    return size_t(data.tellp());
}
static void array(const Vec& xs) {
    std::cout << '[';
    bool first = true;
    for (double x : xs) {
        check(std::isfinite(x));
        if (!first) std::cout << ',';
        std::cout << x;
        first = false;
    }
    std::cout << ']';
}

struct Job {
    bool cal;
    unsigned groups, width = 1, patients = 0;
    Vec input = Vec(slots), active = Vec(slots), target;
    std::vector<unsigned> ends;
    explicit Job(char mode) : cal(mode == 'C') {
        check((cal || mode == 'O') && bool(std::cin >> groups) && groups && groups <= 32);
        if (cal) {
            check(bool(std::cin >> width) && width && width <= slots/groups && !(width & (width-1)));
            for (unsigned g=0; g<groups; ++g) {
                unsigned n;
                check(bool(std::cin >> n) && n && n<=width);
                ends.push_back(n);
                target.push_back(number());
                check(target.back()>0 && target.back()<=n);
                for (unsigned i=0; i<n; ++i) {
                    input[g*width+i]=number();
                    check(std::abs(input[g*width+i])<=1);
                    active[g*width+i]=1;
                }
            }
        } else {
            check(groups==2 || groups==7 || groups==9);
            while (width<groups-1) width*=2;
            check(bool(std::cin >> patients) && patients && patients<=slots/(2*width*groups));
            for (unsigned y=0; y<groups; ++y) {
                target.push_back(number());
                check(std::abs(target.back())<=1 || target.back()==2); // public saturation
            }
            for (unsigned b=0; b<patients; ++b) {
                Vec z(groups);
                for (auto& x:z) x=number();
                for (unsigned y=0; y<groups; ++y) {
                    unsigned pos=(b*groups+y)*width;
                    for (unsigned j=0; j<groups; ++j) if (j!=y) {
                        check(std::abs(z[j]-z[y])<=1);
                        input[pos]=z[j];
                        input[pos+slots/2]=z[y];
                        active[pos++]=target[y]!=2;
                    }
                }
            }
        }
    }
};

struct Result {
    size_t up=0, down=0;
    double elapsed=0, he=0;
    Vec scores, values, hi;
};

// Count serialized key bytes without retaining an additional multi-GiB copy.
struct ByteCounter : std::streambuf {
    size_t total = 0;
    std::streamsize xsputn(const char*, std::streamsize n) override {
        total += n;
        return n;
    }
    int_type overflow(int_type ch) override {
        if (!traits_type::eq_int_type(ch,traits_type::eof())) ++total;
        return traits_type::not_eof(ch);
    }
};

struct Audit {
    CryptoContext<DCRTPoly> cc;
    KeyPair<DCRTPoly> keys;
    Audit() {
        const auto start=Clock::now();
        CCParams<CryptoContextCKKSRNS> p;
        p.SetSecurityLevel(HEStd_128_classic);
        p.SetScalingModSize(48);
        p.SetNumLargeDigits(6);
        p.SetFirstModSize(60);
        p.SetRingDim(65536);
        p.SetMultiplicativeDepth(27);
        p.SetBatchSize(slots);
        cc=GenCryptoContext(p);
        for (auto f:{PKE,KEYSWITCH,LEVELEDSHE,ADVANCEDSHE}) cc->Enable(f);
        keys=cc->KeyGen();
        cc->EvalMultKeyGen(keys.secretKey);
        std::vector<int32_t> shifts{int(slots/2)};
        for (int i=1; i<4096; i*=2) shifts.push_back(i);
        cc->EvalRotateKeyGen(keys.secretKey, shifts);
        using Context=CryptoContextImpl<DCRTPoly>;
        size_t setup=0;
        for (bool mult:{true,false}) {
            ByteCounter counter;
            std::ostream data(&counter);
            const auto& tag=keys.secretKey->GetKeyTag();
            check(mult ? Context::SerializeEvalMultKey(data,SerType::BINARY,tag)
                       : Context::SerializeEvalAutomorphismKey(data,SerType::BINARY,tag));
            check(data.good());
            setup+=counter.total;
        }
        std::cout << "{\"scale_bits\":48,\"depth\":27,\"ring_dimension\":65536,\"eval_key_bytes\":" << setup << ",\"setup_ms\":" << ms(start)
                  << ",\"openfhe_internal_openmp\":" << OF_INTERNAL_OMP
                  << ",\"peak_rss_bytes\":" << rss() << "}" << std::endl;
    }
    Vec decode(const CT& ct) const {
        Plaintext pt;
        check(cc->Decrypt(keys.secretKey,ct,&pt).isValid);
        pt->SetLength(slots);
        return pt->GetRealPackedValue();
    }
    Plaintext plain(const Vec& x, const CT& at) const {
        return cc->MakeCKKSPackedPlaintext(x,1,at->GetLevel(),nullptr,slots);
    }
    CT indicator(CT x, bool cal) const {
        for (int i=cal ? -1 : 0; i<int(kMinimaxStages.size()); ++i) {
            const auto& a=kMinimaxStages[std::max(i,0)];
            const bool last=i+1==int(kMinimaxStages.size());
            const auto s=kMinimaxScale*(last ? 2 : 1);
            Vec poly{last ? .5 : 0.,a[0]/s,0,a[1]/s,0,a[2]/s,0,a[3]/s};
            while (!poly.back()) poly.pop_back();
            x=cc->EvalPoly(x,poly);
        }
        return x;
    }
    // Each group starts on a width boundary. Only group starts are read after reduction.
    Result run(const Job& j, bool probe) const {
        Result r;
        const auto start=Clock::now();
        auto input=cc->Encrypt(keys.publicKey,cc->MakeCKKSPackedPlaintext(j.input));
        r.up=bytes(input);
        const auto w=j.width, c=j.groups;
        if (j.cal) {
            Vec lo(c,-1), hi(c,1), mid(c), shift(slots), scale(slots);
            if (probe) {
                auto raw=decode(input);
                for (unsigned g=0; g<c; ++g)
                    r.scores.insert(r.scores.end(),raw.begin()+g*w,raw.begin()+g*w+j.ends[g]);
            }
            for (unsigned round=0; round<12; ++round) {
                const auto begin=Clock::now();
                for (unsigned g=0; g<c; ++g) {
                    mid[g]=(lo[g]+hi[g])/2;
                    std::fill_n(shift.begin()+g*w,w,mid[g]);
                    std::fill_n(scale.begin()+g*w,w,-1/(1+std::abs(mid[g])));
                }
                auto bias=plain(shift,input);
                auto a=cc->EvalSub(input,bias);
                auto ind=indicator(cc->EvalMult(a,plain(scale,a)),true);
                auto sum=cc->EvalMult(ind,plain(j.active,ind));
                sum=cc->Compress(sum,3);
                for (unsigned step=1; step<w; step*=2)
                    sum=cc->EvalAdd(sum,cc->EvalRotate(sum,step));
                // Return only the requested aggregates to the trusted audit owner.
                Vec keep(slots);
                for (unsigned g=0; g<c; ++g) keep[g*w]=1;
                sum=cc->EvalMult(sum,plain(keep,sum));
                r.he+=ms(begin);
                r.down+=bytes(sum);
                const auto counts=decode(sum);
                for (unsigned g=0; g<c; ++g) {
                    const auto count=counts[g*w];
                    check(std::isfinite(count));
                    r.values.push_back(count);
                    (count>=j.target[g] ? hi[g] : lo[g])=mid[g];
                }
                r.up+=c*sizeof(double); // public midpoints
            }
            r.hi=hi;
        } else {
            const auto begin=Clock::now();
            auto diff=cc->EvalSub(input,cc->EvalRotate(input,slots/2));
            if (probe) {
                const auto raw=decode(diff);
                for (unsigned i=0; i<j.patients*c; ++i)
                    r.scores.insert(r.scores.end(),raw.begin()+i*w,raw.begin()+i*w+c-1);
            }
            Vec q(slots), scale(slots), pad(slots);
            for (unsigned i=0; i<j.patients*c; ++i) {
                const double t=j.target[i%c];
                for (unsigned k=i*w; k<(i+1)*w; ++k) {
                    q[k]=t==2 ? 0 : t;
                    scale[k]=-1/(1+std::abs(q[k]));
                    pad[k]=1-j.active[k];
                }
            }
            auto bias=plain(q,diff);
            auto a=cc->EvalSub(diff,bias);
            auto prod=indicator(cc->EvalMult(a,plain(scale,a)),false);
            prod=cc->EvalMult(prod,plain(j.active,prod));
            auto neutral=plain(pad,prod);
            prod=cc->EvalAdd(prod,neutral);
            for (unsigned step=1; step<w; step*=2)
                prod=cc->EvalMult(prod,cc->EvalRotate(prod,step));
            Vec keep(slots);
            for (unsigned i=0; i<j.patients*c; ++i) keep[i*w]=1;
            prod=cc->EvalMult(prod,plain(keep,prod));
            prod=cc->Compress(prod,3);
            r.he=ms(begin);
            r.down=bytes(prod);
            const auto decoded=decode(prod);
            for (unsigned i=0; i<j.patients*c; ++i) r.values.push_back(decoded[i*w]);
        }
        r.elapsed=ms(start);
        return r;
    }
};

int main() {
    try {
        std::cout << std::setprecision(17);
        omp_set_dynamic(0);
        Audit audit;
        char mode;
        while (std::cin >> mode) {
            int workers;
            check(bool(std::cin >> workers) && workers>=0 && workers<=16);
            Job job(mode);
            const int count=std::max(workers,1);
            std::vector<Result> runs(count);
            std::vector<std::exception_ptr> failures(count);
            const auto start=Clock::now();
            int team=0;
#pragma omp parallel num_threads(count)
            {
#pragma omp single
                team=omp_get_num_threads();
                const int i=omp_get_thread_num();
                try { runs[i]=audit.run(job,workers==0); }
                catch (...) { failures[i]=std::current_exception(); }
            }
            const auto wall=ms(start);
            check(team==count);
            for (const auto& f:failures) if (f) std::rethrow_exception(f);
            const auto& r=runs.front();
            Vec times, he;
            for (const auto& entry:runs) {
                check(entry.up==r.up && entry.down==r.down && entry.hi==r.hi);
                for (size_t i=0; i<entry.values.size(); ++i)
                    check(std::isfinite(entry.values[i]) && (job.cal ||
                          ((entry.values[i]>=.5)==(r.values[i]>=.5))));
                times.push_back(entry.elapsed);
                he.push_back(entry.he);
            }
            std::cout << "{\"wall_ms\":" << wall << ",\"workers\":" << team
                      << ",\"upload\":" << r.up << ",\"download\":" << r.down
                      << ",\"peak_rss_bytes\":" << rss() << ",\"scores\":";
            array(r.scores);
            std::cout << ",\"values\":";
            array(r.values);
            std::cout << ",\"hi\":";
            array(r.hi);
            std::cout << ",\"latency_ms\":";
            array(times);
            std::cout << ",\"he_ms\":";
            array(he);
            std::cout << "}" << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
